//! Verified reads of the SAE and crosscoder weight files.
use crate::web::ApiError;
use axum::body::{Body, Bytes};
use axum::http::StatusCode;
use sha2::{Digest as _, Sha256};
use std::{
    fs::File,
    io::{Read, Seek as _},
    path::Path,
};

fn open(path: &Path) -> Result<File, ApiError> {
    File::open(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            ApiError(StatusCode::GONE, "The weights were removed".into())
        } else {
            ApiError::storage(error)
        }
    })
}

fn mismatch() -> ApiError {
    ApiError::storage("the weight file does not match its recorded digest")
}

/// The whole file, only if it has the recorded digest.
pub(crate) fn read(path: &Path, digest: &str) -> Result<Vec<u8>, ApiError> {
    let mut bytes = Vec::new();
    open(path)?
        .read_to_end(&mut bytes)
        .map_err(ApiError::storage)?;
    if format!("{:x}", Sha256::digest(&bytes)) != digest {
        return Err(mismatch());
    }
    Ok(bytes)
}

/// Open the file and check its digest without holding it in memory.
pub(crate) fn verified(path: &Path, digest: &str) -> Result<(File, u64), ApiError> {
    let mut file = open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1 << 16];
    let mut length = 0;
    loop {
        let count = file.read(&mut buffer).map_err(ApiError::storage)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
        length += count as u64;
    }
    if format!("{:x}", hash.finalize()) != digest {
        return Err(mismatch());
    }
    file.rewind().map_err(ApiError::storage)?;
    Ok((file, length))
}

/// Send the open file in chunks. A slow client holds only the file.
pub(crate) fn body(file: File) -> Body {
    Body::from_stream(futures_util::stream::try_unfold(file, |mut file| async {
        tokio::task::spawn_blocking(move || {
            let mut chunk = vec![0; 1 << 16];
            let count = file.read(&mut chunk)?;
            chunk.truncate(count);
            Ok::<_, std::io::Error>((count > 0).then(|| (Bytes::from(chunk), file)))
        })
        .await
        .map_err(std::io::Error::other)?
    }))
}
