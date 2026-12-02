//! The picture cache: the thumbnails and previews the person opened, in files under the shell's
//! caches folder, capped in size, least recently used out first (`INTERFACE.md` section 13).
//!
//! The folder is the shell's `Caches` directory, which the system may empty at any time, so the
//! cache holds nothing that is not on the server. An entry is a file `<root>/<variant>/<image_id>`;
//! the index of sizes and use order is rebuilt from the folder when the cache opens (file
//! modification time is the use order) and kept in memory after. A withdrawn photo's files are
//! removed at once ([`Cache::remove_photo`]), and a reset empties the folder ([`Cache::clear`]).

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

/// Which picture of a photo a file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Variant {
    /// The grid's picture.
    Thumbnail,
    /// The viewer's picture.
    Preview,
}

impl Variant {
    /// Both variants.
    pub const ALL: [Self; 2] = [Self::Thumbnail, Self::Preview];

    /// The folder name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Thumbnail => "thumbnail",
            Self::Preview => "preview",
        }
    }
}

/// Why the cache refused.
#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    /// The image id has a character a file name should not take from a server.
    #[error("not an image id: {0:?}")]
    BadId(String),
    /// The file system failed.
    #[error("the cache failed: {0}")]
    Io(#[from] io::Error),
}

#[derive(Debug, Clone, Copy)]
struct Entry {
    size: u64,
    used: u64,
}

#[derive(Debug)]
struct Index {
    entries: HashMap<(Variant, String), Entry>,
    total: u64,
    clock: u64,
    cap: u64,
}

/// The cache of one folder.
#[derive(Debug)]
pub struct Cache {
    root: PathBuf,
    index: Mutex<Index>,
}

impl Cache {
    /// Open the cache at `root` (made when missing) with a size cap in bytes, indexing the files
    /// already there and evicting down to the cap.
    ///
    /// # Errors
    ///
    /// [`CacheError::Io`].
    pub fn open(root: &Path, cap: u64) -> Result<Self, CacheError> {
        let mut found: Vec<(SystemTime, Variant, String, u64)> = Vec::new();
        for variant in Variant::ALL {
            let dir = root.join(variant.as_str());
            fs::create_dir_all(&dir)?;
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                let meta = entry.metadata()?;
                let name = entry.file_name().to_string_lossy().into_owned();
                if meta.is_file() && valid_id(&name) {
                    found.push((meta.modified()?, variant, name, meta.len()));
                } else if meta.is_file() {
                    // A half-written file of a crash, or a stranger: not ours to keep.
                    fs::remove_file(entry.path())?;
                }
            }
        }
        found.sort();
        let mut index = Index {
            entries: HashMap::new(),
            total: 0,
            clock: 0,
            cap,
        };
        for (_, variant, id, size) in found {
            index.clock += 1;
            index.total += size;
            index.entries.insert(
                (variant, id),
                Entry {
                    size,
                    used: index.clock,
                },
            );
        }
        let cache = Self {
            root: root.to_owned(),
            index: Mutex::new(index),
        };
        cache.evict_to_cap()?;
        Ok(cache)
    }

    fn path(&self, variant: Variant, image_id: &str) -> PathBuf {
        self.root.join(variant.as_str()).join(image_id)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Index> {
        self.index
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The file of a cached picture, marking it used.
    ///
    /// # Errors
    ///
    /// [`CacheError::BadId`].
    pub fn get(&self, variant: Variant, image_id: &str) -> Result<Option<PathBuf>, CacheError> {
        check(image_id)?;
        let mut index = self.lock();
        index.clock += 1;
        let clock = index.clock;
        let Some(entry) = index.entries.get_mut(&(variant, image_id.to_owned())) else {
            return Ok(None);
        };
        entry.used = clock;
        let path = self.path(variant, image_id);
        // Best effort: the modification time is what orders the files after a restart.
        if let Ok(file) = fs::File::options().write(true).open(&path) {
            let _ = file.set_modified(SystemTime::now());
        }
        Ok(Some(path))
    }

    /// Store a picture and evict the least recently used ones until the cache is within its cap.
    /// A picture larger than the cap is not stored and the answer is `None`.
    ///
    /// # Errors
    ///
    /// [`CacheError`].
    pub fn put(
        &self,
        variant: Variant,
        image_id: &str,
        bytes: &[u8],
    ) -> Result<Option<PathBuf>, CacheError> {
        check(image_id)?;
        let size = bytes.len() as u64;
        if size > self.lock().cap {
            return Ok(None);
        }
        let path = self.path(variant, image_id);
        let partial = path.with_extension("part");
        fs::write(&partial, bytes)?;
        fs::rename(&partial, &path)?;
        {
            let mut index = self.lock();
            index.clock += 1;
            let used = index.clock;
            if let Some(old) = index
                .entries
                .insert((variant, image_id.to_owned()), Entry { size, used })
            {
                index.total -= old.size;
            }
            index.total += size;
        }
        self.evict_to_cap()?;
        Ok(Some(path))
    }

    /// Remove both pictures of a photo the feed withdrew.
    ///
    /// # Errors
    ///
    /// [`CacheError`].
    pub fn remove_photo(&self, image_id: &str) -> Result<(), CacheError> {
        check(image_id)?;
        for variant in Variant::ALL {
            self.remove(variant, image_id)?;
        }
        Ok(())
    }

    /// Remove every file (a reset of the feed).
    ///
    /// # Errors
    ///
    /// [`CacheError`].
    pub fn clear(&self) -> Result<(), CacheError> {
        let keys: Vec<(Variant, String)> = self.lock().entries.keys().cloned().collect();
        for (variant, id) in keys {
            self.remove(variant, &id)?;
        }
        Ok(())
    }

    /// Change the cap and evict down to it.
    ///
    /// # Errors
    ///
    /// [`CacheError`].
    pub fn set_cap(&self, cap: u64) -> Result<(), CacheError> {
        self.lock().cap = cap;
        self.evict_to_cap()
    }

    /// Bytes held.
    #[must_use]
    pub fn used_bytes(&self) -> u64 {
        self.lock().total
    }

    /// The cap in bytes.
    #[must_use]
    pub fn cap(&self) -> u64 {
        self.lock().cap
    }

    fn remove(&self, variant: Variant, image_id: &str) -> Result<(), CacheError> {
        let gone = self.lock().entries.remove(&(variant, image_id.to_owned()));
        if let Some(entry) = gone {
            let mut index = self.lock();
            index.total -= entry.size;
        }
        match fs::remove_file(self.path(variant, image_id)) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }

    fn evict_to_cap(&self) -> Result<(), CacheError> {
        loop {
            let victim = {
                let index = self.lock();
                if index.total <= index.cap {
                    return Ok(());
                }
                index
                    .entries
                    .iter()
                    .min_by_key(|(_, entry)| entry.used)
                    .map(|(key, _)| key.clone())
            };
            let Some((variant, id)) = victim else {
                return Ok(());
            };
            self.remove(variant, &id)?;
        }
    }
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn check(id: &str) -> Result<(), CacheError> {
    if valid_id(id) {
        Ok(())
    } else {
        Err(CacheError::BadId(id.to_owned()))
    }
}
