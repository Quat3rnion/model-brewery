//! Write-only worker settings use a private directory and atomic replacement.
use fs2::FileExt;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read as _, Write as _},
    os::{
        fd::AsRawFd as _,
        unix::{
            ffi::OsStrExt as _,
            fs::{MetadataExt as _, OpenOptionsExt as _},
        },
    },
    path::{Path, PathBuf},
};

fn unsafe_path() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "credential storage is not private",
    )
}

pub struct PrivateFile {
    directory: File,
    path: PathBuf,
}

impl PrivateFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let parent = path.parent().ok_or_else(unsafe_path)?;
        let directory = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(parent)?;
        let metadata = directory.metadata()?;
        // Bind all later operations to this canonical private directory inode.
        let dir_fd = PathBuf::from(format!("/proc/self/fd/{}", directory.as_raw_fd()));
        if metadata.uid() != unsafe { libc::geteuid() }
            || metadata.mode() & 0o7777 != 0o700
            || fs::read_link(&dir_fd)?.as_os_str() != parent.as_os_str()
        {
            return Err(unsafe_path());
        }
        Ok(Self {
            directory,
            path: dir_fd.join(path.file_name().ok_or_else(unsafe_path)?),
        })
    }

    pub fn configured(&self) -> io::Result<bool> {
        Ok(self.credential_metadata()?.is_some())
    }

    fn credential_metadata(&self) -> io::Result<Option<fs::Metadata>> {
        match fs::symlink_metadata(&self.path) {
            Ok(md)
                if md.is_file()
                    && md.uid() == unsafe { libc::geteuid() }
                    && md.mode() & 0o7777 == 0o600
                    && md.nlink() == 1 =>
            {
                Ok(Some(md))
            }
            Ok(_) => Err(unsafe_path()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Compare executor slots without reading the credential or sending its
    /// path. Only workers sharing this host, directory inode and leaf match.
    pub fn slot_id(&self) -> io::Result<String> {
        let directory = self.directory.metadata()?;
        let mut hash = Sha256::new();
        hash.update(b"brewery-hf-token-slot-v1\0");
        hash.update(fs::read("/proc/sys/kernel/random/boot_id")?);
        hash.update(directory.dev().to_be_bytes());
        hash.update(directory.ino().to_be_bytes());
        hash.update(self.path.file_name().ok_or_else(unsafe_path)?.as_bytes());
        Ok(format!("{:x}", hash.finalize()))
    }

    pub fn change(&self, token: Option<&str>) -> io::Result<bool> {
        self.mutate(|| self.change_locked(token))
    }

    /// An opaque identity for the current atomically replaced file, not a
    /// hash of the token. Re-setting the same token creates a new generation.
    pub fn generation(&self) -> io::Result<Option<String>> {
        let Some(metadata) = self.credential_metadata()? else {
            return Ok(None);
        };
        let mut hash = Sha256::new();
        hash.update(b"brewery-hf-token-generation-v1\0");
        hash.update(self.slot_id()?);
        hash.update(metadata.dev().to_be_bytes());
        hash.update(metadata.ino().to_be_bytes());
        hash.update(metadata.ctime().to_be_bytes());
        hash.update(metadata.ctime_nsec().to_be_bytes());
        Ok(Some(format!("{:x}", hash.finalize())))
    }

    pub fn remove_generation(&self, expected: &str) -> io::Result<bool> {
        self.mutate(|| match self.generation()?.as_deref() {
            None => Ok(false),
            Some(current) if current == expected => self.change_locked(None),
            Some(_) => Err(io::Error::other("credential generation changed")),
        })
    }

    fn mutate(&self, change: impl FnOnce() -> io::Result<bool>) -> io::Result<bool> {
        FileExt::try_lock_exclusive(&self.directory)?;
        let result = change();
        FileExt::unlock(&self.directory)?;
        result
    }

    /// Share the credential directory lock for the entire publication, not
    /// just the read. A delayed mutation on another executor then fails busy.
    pub fn pin_for_publication(&self) -> io::Result<()> {
        FileExt::try_lock_shared(&self.directory)
    }

    fn change_locked(&self, token: Option<&str>) -> io::Result<bool> {
        let present = self.configured()?;
        if let Some(token) = token {
            let mut file = tempfile::Builder::new()
                .prefix(".credential-")
                .tempfile_in(self.path.parent().ok_or_else(unsafe_path)?)?;
            file.write_all(token.as_bytes())?;
            file.as_file().sync_all()?;
            file.persist(&self.path).map_err(|e| e.error)?;
            self.directory.sync_all()?;
        } else if present {
            fs::remove_file(&self.path)?;
            self.directory.sync_all()?;
        }
        Ok(token.is_some())
    }

    pub fn read(&self, limit: u64) -> io::Result<Option<String>> {
        let file = match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&self.path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let m = file.metadata()?;
        if !m.is_file()
            || m.uid() != unsafe { libc::geteuid() }
            || m.mode() & 0o7777 != 0o600
            || m.nlink() != 1
            || m.len() > limit
        {
            return Err(unsafe_path());
        }
        let mut data = String::new();
        file.take(limit + 1).read_to_string(&mut data)?;
        if data.len() as u64 > limit {
            return Err(unsafe_path());
        }
        Ok(Some(data))
    }
}
