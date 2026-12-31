//! Encrypted-at-rest storage for an optional Hugging Face access token.

use crate::domain::now;
use anyhow::{Context, bail};
use ring::{
    aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey},
    rand::{SecureRandom, SystemRandom},
};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, DirBuilder, File, OpenOptions},
    io::{self, Read as _, Write as _},
    os::{
        fd::AsRawFd as _,
        unix::fs::{DirBuilderExt as _, MetadataExt as _, OpenOptionsExt as _},
    },
    path::{Path, PathBuf},
};

pub const KEY_FILE_NAME: &str = "hf-token.key";
pub const NONCE_LEN: usize = 12;
const KEY_LEN: usize = 32;
const AAD: &[u8] = b"brewery-hf-token-vault-v1";

#[derive(Clone, PartialEq, Eq)]
pub struct EncryptedToken {
    pub nonce: [u8; NONCE_LEN],
    pub ciphertext: Vec<u8>,
    pub hint: String,
    pub updated_at_ms: u64,
}

impl std::fmt::Debug for EncryptedToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncryptedToken")
            .field("nonce_len", &self.nonce.len())
            .field("ciphertext_len", &self.ciphertext.len())
            .field("hint", &self.hint)
            .field("updated_at_ms", &self.updated_at_ms)
            .finish()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfTokenStatus {
    pub configured: bool,
    pub updated_at_ms: Option<u64>,
    pub hint: Option<String>,
}

impl HfTokenStatus {
    pub fn unconfigured() -> Self {
        Self {
            configured: false,
            updated_at_ms: None,
            hint: None,
        }
    }
}

pub struct HfTokenVault {
    key: LessSafeKey,
    rng: SystemRandom,
}

impl std::fmt::Debug for HfTokenVault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfTokenVault").finish_non_exhaustive()
    }
}

impl HfTokenVault {
    /// Load or create the mode-`0600` 32-byte key file inside `data_dir`.
    pub fn open(data_dir: &Path) -> anyhow::Result<Self> {
        let (directory, dir_fd, uid) = open_vault_dir(data_dir, true)?;
        let key_path = dir_fd.join(KEY_FILE_NAME);
        let rng = SystemRandom::new();
        let key_bytes = match read_key_file(&key_path, uid)? {
            Some(bytes) => bytes,
            None => create_key_file(&directory, &dir_fd, &key_path, &rng, uid)?,
        };
        vault_from_key(key_bytes, rng)
    }

    /// Load an existing mode-`0600` 32-byte key file without creating one.
    pub fn open_existing(data_dir: &Path) -> anyhow::Result<Self> {
        let (_directory, dir_fd, uid) = open_vault_dir(data_dir, false)?;
        let key_path = dir_fd.join(KEY_FILE_NAME);
        let key_bytes = read_key_file(&key_path, uid)?
            .ok_or_else(|| anyhow::anyhow!("HF token vault key file is missing"))?;
        vault_from_key(key_bytes, SystemRandom::new())
    }

    pub fn encrypt(&self, plaintext: &str) -> anyhow::Result<EncryptedToken> {
        if plaintext.is_empty()
            || !plaintext.is_ascii()
            || plaintext
                .bytes()
                .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
        {
            bail!("Hugging Face token must be non-empty ASCII without whitespace");
        }
        let mut nonce = [0u8; NONCE_LEN];
        self.rng
            .fill(&mut nonce)
            .map_err(|_| anyhow::anyhow!("failed to generate nonce"))?;
        let mut ciphertext = plaintext.as_bytes().to_vec();
        self.key
            .seal_in_place_append_tag(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(AAD),
                &mut ciphertext,
            )
            .map_err(|_| anyhow::anyhow!("failed to encrypt Hugging Face token"))?;
        Ok(EncryptedToken {
            nonce,
            ciphertext,
            hint: mask_hint(plaintext),
            updated_at_ms: now(),
        })
    }

    pub fn decrypt(&self, enc: &EncryptedToken) -> anyhow::Result<String> {
        if enc.ciphertext.len() < AES_256_GCM.tag_len() {
            bail!("failed to decrypt stored Hugging Face token");
        }
        let mut buf = enc.ciphertext.clone();
        let plaintext = self
            .key
            .open_in_place(
                Nonce::assume_unique_for_key(enc.nonce),
                Aad::from(AAD),
                &mut buf,
            )
            .map_err(|_| anyhow::anyhow!("failed to decrypt stored Hugging Face token"))?;
        let token = std::str::from_utf8(plaintext).map(str::to_owned);
        clear_bytes(&mut buf);
        token.map_err(|_| anyhow::anyhow!("stored Hugging Face token is not valid UTF-8"))
    }
}

pub fn mask_hint(token: &str) -> String {
    if let Some(rest) = token.strip_prefix("hf_") {
        if rest.len() >= 8 {
            return format!("hf_...{}", &rest[rest.len() - 4..]);
        }
        return "hf_...".to_owned();
    }
    if token.len() >= 8 {
        return format!("...{}", &token[token.len() - 4..]);
    }
    "...".to_owned()
}

fn open_vault_dir(data_dir: &Path, create: bool) -> anyhow::Result<(File, PathBuf, u32)> {
    if create {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(data_dir)
            .context("failed to create HF token vault directory")?;
    }
    let directory = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(data_dir)
        .context("failed to open HF token vault directory")?;
    let dir_meta = directory.metadata()?;
    // SAFETY: geteuid has no arguments and no memory or process side effects.
    let uid = unsafe { libc::geteuid() };
    if dir_meta.uid() != uid || dir_meta.mode() & 0o077 != 0 {
        bail!("HF token vault directory must be private (mode 0700)");
    }
    let dir_fd = PathBuf::from(format!("/proc/self/fd/{}", directory.as_raw_fd()));
    Ok((directory, dir_fd, uid))
}

fn vault_from_key(mut key_bytes: [u8; KEY_LEN], rng: SystemRandom) -> anyhow::Result<HfTokenVault> {
    let unbound = UnboundKey::new(&AES_256_GCM, &key_bytes)
        .map_err(|_| anyhow::anyhow!("invalid HF token vault key"))?;
    clear_bytes(&mut key_bytes);
    Ok(HfTokenVault {
        key: LessSafeKey::new(unbound),
        rng,
    })
}

fn read_key_file(key_path: &Path, uid: u32) -> anyhow::Result<Option<[u8; KEY_LEN]>> {
    let mut file = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(key_path)
    {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err).context("failed to open HF token vault key file"),
    };
    let meta = file.metadata()?;
    if !meta.is_file()
        || meta.uid() != uid
        || meta.mode() & 0o7777 != 0o600
        || meta.nlink() != 1
        || meta.len() != KEY_LEN as u64
    {
        bail!("HF token vault key file must be an owned 32-byte regular file with mode 0600");
    }
    let mut bytes = [0u8; KEY_LEN];
    file.read_exact(&mut bytes)
        .context("failed to read HF token vault key file")?;
    Ok(Some(bytes))
}

fn create_key_file(
    directory: &File,
    dir_fd: &Path,
    key_path: &Path,
    rng: &SystemRandom,
    uid: u32,
) -> anyhow::Result<[u8; KEY_LEN]> {
    let mut bytes = [0u8; KEY_LEN];
    rng.fill(&mut bytes)
        .map_err(|_| anyhow::anyhow!("failed to generate HF token vault key"))?;
    let mut suffix = [0u8; 8];
    rng.fill(&mut suffix)
        .map_err(|_| anyhow::anyhow!("failed to generate temporary key filename"))?;
    let tmp_name = format!(
        ".hf-token-key-{}-{}",
        std::process::id(),
        suffix.iter().fold(String::new(), |mut out, b| {
            use std::fmt::Write as _;
            let _ = write!(out, "{b:02x}");
            out
        })
    );
    let tmp_path = dir_fd.join(tmp_name);
    let write_res = (|| -> io::Result<()> {
        let mut tmp = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&tmp_path)?;
        tmp.write_all(&bytes)?;
        tmp.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        clear_bytes(&mut bytes);
        return Err(err).context("failed to write HF token vault key file");
    }
    let link_res = fs::hard_link(&tmp_path, key_path);
    let _ = fs::remove_file(&tmp_path);
    match link_res {
        Ok(()) => {
            directory
                .sync_all()
                .context("failed to sync HF token vault directory")?;
            Ok(bytes)
        }
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
            clear_bytes(&mut bytes);
            read_key_file(key_path, uid)?
                .ok_or_else(|| anyhow::anyhow!("HF token vault key file disappeared"))
        }
        Err(err) => {
            clear_bytes(&mut bytes);
            Err(err).context("failed to install HF token vault key file")
        }
    }
}

pub(crate) fn clear_bytes(bytes: &mut [u8]) {
    for byte in bytes {
        // SAFETY: byte is a valid, aligned, mutable reference within the slice.
        unsafe { std::ptr::write_volatile(byte, 0) };
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn clear_string(secret: &mut String) {
    // SAFETY: zero bytes are valid UTF-8 and we clear the string right after.
    unsafe { clear_bytes(secret.as_bytes_mut()) };
    secret.clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, os::unix::fs::PermissionsExt};

    const TOKEN: &str = "hf_fixture_NotARealCredential_17";

    #[test]
    fn round_trip_encrypt_decrypt_preserves_token_and_masks_hint() {
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();

        let vault = HfTokenVault::open(dir.path()).unwrap();
        let key_path = dir.path().join(KEY_FILE_NAME);
        let key_meta = fs::metadata(&key_path).unwrap();
        assert_eq!(key_meta.permissions().mode() & 0o7777, 0o600);
        assert_eq!(key_meta.len(), 32);

        let first = vault.encrypt(TOKEN).unwrap();
        let second = vault.encrypt(TOKEN).unwrap();

        assert_ne!(first.nonce, second.nonce);
        assert_ne!(first.ciphertext.as_slice(), TOKEN.as_bytes());
        assert!(
            !first
                .ciphertext
                .windows(TOKEN.len())
                .any(|w| w == TOKEN.as_bytes())
        );
        assert_eq!(first.hint, "hf_...l_17");
        assert!(!first.hint.contains("NotAReal"));
        assert!(first.updated_at_ms > 0);
        assert_eq!(mask_hint("hf_1234"), "hf_...");
        assert_eq!(mask_hint("short"), "...");
        assert_eq!(mask_hint("plain_secret_9876"), "...9876");

        let reopened = HfTokenVault::open(dir.path()).unwrap();
        assert_eq!(reopened.decrypt(&first).unwrap(), TOKEN);
        assert_eq!(reopened.decrypt(&second).unwrap(), TOKEN);
    }

    #[test]
    fn corrupted_ciphertext_or_wrong_key_returns_error_without_plaintext() {
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        fs::set_permissions(dir_a.path(), fs::Permissions::from_mode(0o700)).unwrap();
        fs::set_permissions(dir_b.path(), fs::Permissions::from_mode(0o700)).unwrap();

        let vault_a = HfTokenVault::open(dir_a.path()).unwrap();
        let vault_b = HfTokenVault::open(dir_b.path()).unwrap();
        let mut enc = vault_a.encrypt(TOKEN).unwrap();

        let wrong_key_err = vault_b.decrypt(&enc).unwrap_err().to_string();
        assert!(!wrong_key_err.contains(TOKEN));

        enc.ciphertext[0] ^= 0x55;
        let corrupt_err = vault_a.decrypt(&enc).unwrap_err().to_string();
        assert!(!corrupt_err.contains(TOKEN));

        // Loose key permissions must be rejected.
        let key_path = dir_a.path().join(KEY_FILE_NAME);
        fs::set_permissions(&key_path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(HfTokenVault::open(dir_a.path()).is_err());

        // Non-ASCII and empty tokens must be rejected by encrypt.
        assert!(vault_b.encrypt("").is_err());
        assert!(vault_b.encrypt("hf_caf\u{00e9}").is_err());
        assert!(vault_b.encrypt("hf_bad\nline").is_err());
    }

    #[test]
    fn open_existing_fails_without_creating_key_when_missing() {
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let key_path = dir.path().join(KEY_FILE_NAME);
        assert!(!key_path.exists());
        assert!(HfTokenVault::open_existing(dir.path()).is_err());
        assert!(!key_path.exists());
    }
}
