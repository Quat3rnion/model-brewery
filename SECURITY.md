# Security policy

## Report a vulnerability

Report a vulnerability in private. On the GitHub repository, open the **Security** tab and select **Report a vulnerability**. Do not open a public issue or pull request for it.

Include the commit that you tested, the steps to reproduce, and the effect. Remove tokens, keys, private paths, and host addresses from your report.

## Supported versions

Only the `main` branch and the newest release are supported.

## By design

The operator is trusted. The following behavior is not a vulnerability:

- The controller has no login on its loopback listener.
- The optional HTTPS gateway for LAN and tailnet access does not ask for a login. Each client on an allowed network has controller operator permissions.
- The MCP endpoint at `/mcp` has no separate token. It uses the same access checks as the workbench.
- A client with direct workbench access can call the publish approval endpoint without the web page. The controller has no separate operator identity.
- By explicit owner approval, the controller can store one optional Hugging Face access token encrypted at rest (AES-256-GCM via `ring`) in the SQLite `hf_token_vault` table, sealed with a 32-byte key in `hf-token.key` (mode `0600`) inside the mode-`0700` `BREWERY_DATA` directory. Status endpoints return only `configured`, `updated_at_ms`, and a masked `hint`. Plaintext tokens are never returned by GET endpoints, written to logs, or exposed through MCP. Operators can rotate or delete the token with `PUT` or `DELETE /api/settings/hf-token`.

Some operator routes need an operator bearer token. A way around that token is a vulnerability. When `BREWERY_HF_OPERATOR_FILE` is configured, its bearer token stays required on `/api/admin/hf-publish` and the vaulted token does not bypass it. A way past the gateway checks of the client network, `Host`, or `Origin` is also a vulnerability.

Do not expose the controller on a public interface. Allow only trusted client networks on the gateway. See [Run the controller](OPERATOR.md#run-the-controller) and [MCP for weight-space work](OPERATOR.md#mcp-for-weight-space-work).

## What is of interest

- Model files and other inputs that cause code execution, memory errors, or access outside their directory.
- Worker replies that the controller accepts without the necessary checks.
- Paths that leave the model directories or the worker directories that the operator configured.
- Secrets that appear in logs, API replies, job records, or published artifacts. Examples are access tokens, provider API keys, and SSH keys.
- An MCP client or a hosted agent that can do an operator-only action, for example a publish approval.
