//! The print PDF writer: a `print_render/1` document and a folder of crop JPEGs become one PDF.
//!
//! krilla writes the pages, the font subsets and the JPEG streams (the file's bytes, never decoded); for
//! `pdf_x4` a lopdf pass adds the PDF/X-4 identification. `jpeg_tag` copies print JPEGs with the sRGB profile and a
//! 300 ppi density. The command line is added by the lane that owns it (`INTERFACE.md` section 7).
#![forbid(unsafe_code)]

pub mod document;
pub mod jpeg_tag;
pub mod pdf;
pub mod report;
