//! Free disk and remove the output of one finished job, for a rotation
//! campaign. A request names a job ID and a kind, never a path: the worker
//! finds the files below its own roots.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// The private HF tree of an indexed scratch job.
    Tree,
    /// The private GGUF of a conversion of an indexed revision.
    Gguf,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Request {
    Free,
    Purge { id: String, kind: Kind },
}

#[derive(Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "reply", content = "data", rename_all = "snake_case")]
pub enum Reply {
    Free {
        free_bytes: u64,
    },
    /// `bytes` is 0 when the files were already gone.
    Purged {
        bytes: u64,
        free_bytes: u64,
    },
    Refused {
        reason: String,
    },
}
