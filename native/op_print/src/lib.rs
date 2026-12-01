//! The print PDF writer: a `print_render/1` document and a folder of crop JPEGs become one PDF.
//!
//! krilla writes the pages, the font subsets and the JPEG streams (the file's bytes, never decoded); for
//! `pdf_x4` a lopdf pass adds the PDF/X-4 identification. The command line and the JPEG tagging are
//! added by the lane that owns them (`INTERFACE.md` section 7).
#![forbid(unsafe_code)]

pub mod document;
pub mod pdf;
pub mod report;
