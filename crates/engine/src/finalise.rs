//! Finalise and publish an output: sync every file and directory, then rename.
//!
//! The rename is the last step that can leave a destination behind. A caller
//! does all of its checks and writes its records before it publishes.

use anyhow::{ensure, Context, Result};
use std::{
    ffi::CString,
    fs::{self, File},
    io,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
};

/// Publish `src` (a file or a directory) at the fresh path `dest`.
pub(crate) fn publish(src: &Path, dest: &Path) -> Result<()> {
    publish_with(src, dest, &mut |step| match step {
        Step::Sync(path) => File::open(path)?.sync_all(),
        Step::Rename(from, to) => rename_noreplace(from, to),
    })
}

enum Step<'a> {
    Sync(&'a Path),
    Rename(&'a Path, &'a Path),
}

fn publish_with(
    src: &Path,
    dest: &Path,
    run: &mut dyn FnMut(Step) -> io::Result<()>,
) -> Result<()> {
    let parent = dest.parent().context("output has no parent directory")?;
    for path in contents(src)? {
        run(Step::Sync(&path)).context("cannot sync output before publication")?;
    }
    run(Step::Rename(src, dest)).context("cannot publish fresh output")?;
    if let Err(error) = run(Step::Sync(parent)) {
        // A failed job must leave no destination.
        let _ = run(Step::Rename(dest, src));
        return Err(error).context("cannot sync the published output directory");
    }
    Ok(())
}

/// Files and directories under `root`, with each directory after its contents.
fn contents(root: &Path) -> Result<Vec<PathBuf>> {
    let meta = fs::symlink_metadata(root)?;
    let mut found = Vec::new();
    if meta.is_dir() {
        for entry in fs::read_dir(root)? {
            found.extend(contents(&entry?.path())?);
        }
    } else {
        ensure!(meta.is_file(), "output contains a link or special file");
    }
    found.push(root.to_owned());
    Ok(found)
}

fn rename_noreplace(src: &Path, dest: &Path) -> io::Result<()> {
    let src = CString::new(src.as_os_str().as_bytes())?;
    let dest = CString::new(dest.as_os_str().as_bytes())?;
    // SAFETY: Both path arguments are valid C strings for this call.
    if unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            src.as_ptr(),
            libc::AT_FDCWD,
            dest.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bundle(root: &Path) -> PathBuf {
        let src = root.join("stage");
        fs::create_dir_all(src.join("native")).unwrap();
        fs::write(src.join("native/model"), b"payload").unwrap();
        src
    }

    fn record(src: &Path, dest: &Path, fail: Option<&Path>) -> (Result<()>, Vec<String>) {
        let root = src.parent().unwrap();
        let name = |path: &Path| path.strip_prefix(root).unwrap().display().to_string();
        let mut steps = Vec::new();
        let result = publish_with(src, dest, &mut |step| match step {
            Step::Sync(path) => {
                steps.push(format!("sync {}", name(path)));
                if Some(path) == fail {
                    return Err(io::Error::other("fixture"));
                }
                Ok(())
            }
            Step::Rename(from, to) => {
                steps.push(format!("rename {} {}", name(from), name(to)));
                rename_noreplace(from, to)
            }
        });
        (result, steps)
    }

    #[test]
    fn everything_is_synced_before_the_rename_and_the_parent_after() {
        let dir = tempfile::tempdir().unwrap();
        let src = bundle(dir.path());
        let (result, steps) = record(&src, &dir.path().join("out"), None);
        result.unwrap();
        assert_eq!(
            steps,
            [
                "sync stage/native/model",
                "sync stage/native",
                "sync stage",
                "rename stage out",
                "sync ",
            ]
        );
    }

    #[test]
    fn a_failed_sync_leaves_no_destination() {
        for failing in ["stage/native/model", ""] {
            let dir = tempfile::tempdir().unwrap();
            let src = bundle(dir.path());
            let dest = dir.path().join("out");
            let fail = if failing.is_empty() {
                dir.path().to_owned()
            } else {
                dir.path().join(failing)
            };
            let (result, _) = record(&src, &dest, Some(&fail));
            assert!(result.is_err());
            assert!(!dest.exists() && src.join("native/model").exists());
        }
    }

    #[test]
    fn an_existing_destination_is_not_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let src = bundle(dir.path());
        let dest = dir.path().join("out");
        fs::write(&dest, b"keep").unwrap();
        assert!(publish(&src, &dest).is_err());
        assert_eq!(fs::read(&dest).unwrap(), b"keep");
    }
}
