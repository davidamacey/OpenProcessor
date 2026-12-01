//! Crop JPEGs: where a file name may point, the byte budget, and the header read that gives krilla the
//! stream it embeds as it is (`Image::from_jpeg` reads the header only; the entropy-coded bytes are written
//! as the file's own `DCTDecode` stream, RN12 hashed 300 of 300).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use krilla::image::Image;

use crate::document::{ImageItem, Item, MAX_IMAGE_BYTES, RenderDocument};
use crate::report::{ErrorCode, PrintError};

/// How far the file's pixel aspect may differ from its box before the image is refused (0.5 percent).
pub const ASPECT_TOLERANCE: f64 = 0.005;

/// The input folder and the images read from it so far.
pub struct ImageStore {
    root: PathBuf,
    loaded: HashMap<String, Image>,
}

/// An image ready to place.
pub struct Placed {
    /// The krilla image.
    pub image: Image,
    /// Width and height in pixels.
    pub pixels: (u32, u32),
}

impl ImageStore {
    /// Opens the input folder.
    ///
    /// # Errors
    /// `image_missing` when the folder does not exist.
    pub fn open(root: &Path) -> Result<Self, PrintError> {
        let root = root.canonicalize().map_err(|err| {
            PrintError::new(
                ErrorCode::ImageMissing,
                format!("cannot open the input folder: {err}"),
            )
        })?;
        Ok(Self {
            root,
            loaded: HashMap::new(),
        })
    }

    /// The real path of a file of the document: it must exist and stay inside the input folder after
    /// symbolic links are followed.
    fn resolve(&self, file: &str) -> Result<PathBuf, PrintError> {
        let path = self.root.join(file).canonicalize().map_err(|err| {
            let code = if err.kind() == io::ErrorKind::NotFound {
                ErrorCode::ImageMissing
            } else {
                ErrorCode::Io
            };
            PrintError::new(code, format!("cannot open the image: {err}")).file(file)
        })?;
        if path.starts_with(&self.root) {
            Ok(path)
        } else {
            Err(PrintError::new(
                ErrorCode::BadPath,
                "the file resolves outside the input folder",
            )
            .file(file))
        }
    }

    /// Refuses a document whose distinct image files add up to more than [`MAX_IMAGE_BYTES`], from the file
    /// sizes alone (no file is read), and a file that is missing.
    ///
    /// # Errors
    /// `limit_image_bytes`, `image_missing`, `bad_path`.
    pub fn check_budget(&self, doc: &RenderDocument) -> Result<(), PrintError> {
        let mut seen = HashSet::new();
        let mut total = 0_u64;
        for (page, content) in doc.pages.iter().enumerate() {
            for (index, item) in content.items.iter().enumerate() {
                let Item::Image(ImageItem { file, .. }) = item else {
                    continue;
                };
                if !seen.insert(file.as_str()) {
                    continue;
                }
                let path = self.resolve(file).map_err(|err| err.at(page + 1, index))?;
                let size = fs::metadata(&path).map(|meta| meta.len()).map_err(|err| {
                    PrintError::new(ErrorCode::Io, format!("cannot stat the image: {err}"))
                        .at(page + 1, index)
                        .file(file)
                })?;
                total = total.saturating_add(size);
                if total > MAX_IMAGE_BYTES {
                    return Err(PrintError::new(
                        ErrorCode::LimitImageBytes,
                        format!("the images add up to more than {MAX_IMAGE_BYTES} bytes"),
                    )
                    .at(page + 1, index));
                }
            }
        }
        Ok(())
    }

    /// Reads a crop and checks that its pixel aspect matches the box it fills.
    ///
    /// # Errors
    /// `image_missing`, `image_invalid` (not a JPEG krilla reads), `image_aspect`.
    pub fn place(&mut self, file: &str, box_mm: &[f64; 4]) -> Result<Placed, PrintError> {
        let image = match self.loaded.get(file) {
            Some(image) => image.clone(),
            None => {
                let path = self.resolve(file)?;
                let bytes = fs::read(&path).map_err(|err| {
                    PrintError::new(
                        ErrorCode::ImageMissing,
                        format!("cannot read the image: {err}"),
                    )
                    .file(file)
                })?;
                let image = Image::from_jpeg(Arc::new(bytes).into(), false).map_err(|err| {
                    PrintError::new(
                        ErrorCode::ImageInvalid,
                        format!("not a JPEG krilla reads: {err}"),
                    )
                    .file(file)
                })?;
                self.loaded.insert(file.to_owned(), image.clone());
                image
            }
        };
        let pixels = image.size();
        let (width_mm, height_mm) = (box_mm[2] - box_mm[0], box_mm[3] - box_mm[1]);
        let drift = (f64::from(pixels.0) / f64::from(pixels.1)) / (width_mm / height_mm) - 1.0;
        if drift.abs() > ASPECT_TOLERANCE {
            return Err(PrintError::new(
                ErrorCode::ImageAspect,
                format!(
                    "{} x {} pixels is {:.2} percent off the {width_mm:.2} x {height_mm:.2} mm box",
                    pixels.0,
                    pixels.1,
                    drift * 100.0
                ),
            )
            .file(file));
        }
        Ok(Placed { image, pixels })
    }
}
