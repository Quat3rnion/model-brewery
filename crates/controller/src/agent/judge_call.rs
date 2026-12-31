//! One stateless judge request to the saved provider: a system message and the
//! chat of one answer. It has no tools and is no part of an agent session.
//! It follows no redirect, has no second endpoint and reads no error body,
//! because that can repeat the answer or part of the key.
use super::{Kind, MAX_KEY, Provider, has_secret, valid_secret};
use crate::{App, store::Store, web::ApiError};
use axum::http::StatusCode;
use brewery_worker::judge::Message;
use reqwest::{Client, header::HeaderValue};
use serde_json::{Value, json};
use std::time::Duration;

const RESPONSE_BYTES: usize = 256 * 1024;

#[derive(Debug)]
pub(crate) enum CallError {
    /// A transient fault. The caller retries a bounded number of times.
    Retry(String),
    /// A fault of the whole run: authentication, quota or the endpoint.
    Stop(String),
    /// The provider could not judge this one request: its status, or 200 for
    /// a reply that is not a chat completion.
    Row(u16),
}

pub(crate) struct JudgeProvider {
    client: Client,
    provider: Provider,
    key: String,
}

fn unusable(text: &str) -> ApiError {
    ApiError(StatusCode::CONFLICT, text.into())
}

impl JudgeProvider {
    /// The saved provider and its key.
    pub(crate) fn load(app: &App, store: &Store) -> Result<Self, ApiError> {
        let missing = || unusable("Set a provider and its API key in Settings");
        let provider = store
            .agent_provider()
            .map_err(ApiError::storage)?
            .ok_or_else(missing)?;
        let key = app
            .agent
            .secret()?
            .read(MAX_KEY as u64)
            .map_err(|_| unusable("Private provider key storage is not available"))?
            .filter(|key| valid_secret(key))
            .ok_or_else(missing)?;
        let client = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .no_proxy()
            .timeout(Duration::from_secs(provider.request_timeout_seconds))
            .build()
            .map_err(|_| unusable("The provider client is not available"))?;
        Ok(Self {
            client,
            provider,
            key,
        })
    }

    /// Protocol, base URL and model, as the operator sees them.
    pub(crate) fn describe(&self) -> (&'static str, &str, &str) {
        let kind = match self.provider.kind {
            Kind::Anthropic => "anthropic",
            Kind::Openai => "openai",
        };
        (kind, &self.provider.base_url, &self.provider.model)
    }

    pub(crate) fn max_tokens(&self) -> u64 {
        self.provider.max_tokens
    }

    /// True when the text holds the key.
    pub(crate) fn holds_key(&self, text: &str) -> bool {
        has_secret(&json!(text), &self.key)
    }

    /// Send one chat. The first message is the system message.
    pub(crate) async fn call(&self, messages: &[Message]) -> Result<String, CallError> {
        let stop = |text: &str| CallError::Stop(text.into());
        let (system, chat) = messages.split_first().ok_or_else(|| stop("empty chat"))?;
        let provider = &self.provider;
        let max_completion_tokens = provider.uses_max_completion_tokens();
        let mut body = json!({"model":provider.model});
        // OpenAI reasoning models and api.openai.com reject these two names.
        body[if max_completion_tokens {
            "max_completion_tokens"
        } else {
            "max_tokens"
        }] = json!(provider.max_tokens);
        if !max_completion_tokens {
            body["temperature"] = json!(0);
        }
        let (suffix, auth, header) = match provider.kind {
            Kind::Anthropic => {
                body["system"] = json!(system.content);
                body["messages"] = json!(chat);
                ("/messages", self.key.clone(), "x-api-key")
            }
            Kind::Openai => {
                body["messages"] = json!(messages);
                (
                    "/chat/completions",
                    format!("Bearer {}", self.key),
                    "authorization",
                )
            }
        };
        let mut auth =
            HeaderValue::from_str(&auth).map_err(|_| stop("Set a valid provider API key."))?;
        auth.set_sensitive(true);
        let mut request = self
            .client
            .post(format!("{}{suffix}", provider.base_url))
            .header(header, auth)
            .header("Content-Type", "application/json")
            .body(body.to_string());
        if provider.kind == Kind::Anthropic {
            request = request.header("anthropic-version", "2023-06-01");
        }
        let transport = |_| CallError::Retry("The provider request failed or timed out.".into());
        let mut reply = request.send().await.map_err(transport)?;
        let status = reply.status();
        if !status.is_success() {
            let text = format!("The provider answered HTTP {}.", status.as_u16());
            return Err(match status.as_u16() {
                408 | 429 | 500..=599 => CallError::Retry(text),
                // Not a property of one answer: the key, the account, the
                // address, the model or a redirect.
                100..=399 | 401..=405 | 407 => CallError::Stop(text),
                code => CallError::Row(code),
            });
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = reply.chunk().await.map_err(transport)? {
            if bytes.len() + chunk.len() > RESPONSE_BYTES {
                return Err(CallError::Row(status.as_u16()));
            }
            bytes.extend_from_slice(&chunk);
        }
        let malformed = || CallError::Row(status.as_u16());
        let value: Value = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
        if has_secret(&value, &self.key) {
            return Err(stop("The provider returned private data."));
        }
        // A missing text is an unusable verdict, not a fault of the provider.
        let text = match provider.kind {
            Kind::Openai => value["choices"]
                .as_array()
                .filter(|c| c.len() == 1)
                .ok_or_else(malformed)?[0]["message"]["content"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            Kind::Anthropic => value["content"]
                .as_array()
                .ok_or_else(malformed)?
                .iter()
                .filter(|block| block["type"] == "text")
                .filter_map(|block| block["text"].as_str())
                .collect(),
        };
        Ok(text)
    }
}
