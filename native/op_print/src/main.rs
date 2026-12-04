//! `op-print`: writes a print PDF, tags print JPEGs and measures the ground under a caption (`INTERFACE.md`
//! section 7).
//!
//! `op-print pdf`, `op-print tag-jpeg` and `op-print ground` each print one JSON report on stdout and exit 0, or print one JSON error
//! (`{"error": {"code": ..., "message": ...}}`) on stdout and exit non-zero: 2 for a command line that clap
//! refuses, 1 for everything else. The program reads only the files it is given and writes only its output path;
//! it opens no network connection and reads no environment variable.
#![forbid(unsafe_code)]

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::error::ErrorKind;
use clap::{Parser, Subcommand};
use op_print::document::RenderDocument;
use op_print::ground::{GroundRequest, measure};
use op_print::jpeg_tag::{TagList, tag_files};
use op_print::pdf::{Inputs, write_file};
use op_print::report::{ErrorCode, PrintError};

/// The render document is at most this many bytes (a book of 1,000 pages and 4,000 images is far below it).
const MAX_DOCUMENT_BYTES: u64 = 64 << 20;
/// The list of files to tag is at most this many bytes.
const MAX_LIST_BYTES: u64 = 1 << 20;
/// The request of `ground` is at most this many bytes (4,000 regions at about 150 bytes each).
const MAX_REQUEST_BYTES: u64 = 1 << 20;

#[derive(Debug, Parser)]
#[command(
    name = "op-print",
    version,
    about = "Writes a print PDF from a render document and a folder of crop JPEGs, and tags print JPEGs with the \
             sRGB profile and a 300 ppi density"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Write one PDF.
    Pdf {
        /// The `print_render/1` document (JSON).
        #[arg(long)]
        document: PathBuf,
        /// The folder of crop JPEGs the document names.
        #[arg(long)]
        input: PathBuf,
        /// The folder of the Noto font files.
        #[arg(long)]
        fonts: PathBuf,
        /// The folder of the ICC profiles.
        #[arg(long)]
        profiles: PathBuf,
        /// The PDF to write (replaced atomically).
        #[arg(long)]
        output: PathBuf,
    },
    /// Copy JPEGs with the sRGB profile and a 300 ppi density.
    TagJpeg {
        /// The list of file names (JSON).
        #[arg(long)]
        list: PathBuf,
        /// The folder the files are read from.
        #[arg(long)]
        input: PathBuf,
        /// The folder of the ICC profiles.
        #[arg(long)]
        profiles: PathBuf,
        /// The existing folder the tagged files are written to.
        #[arg(long)]
        output: PathBuf,
    },
    /// Print the relative luminance of the cells of parts of crop JPEGs (the ground under captions).
    Ground {
        /// The request (JSON).
        #[arg(long)]
        request: PathBuf,
        /// The folder of crop JPEGs the request names.
        #[arg(long)]
        input: PathBuf,
    },
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) =>
        {
            err.exit()
        }
        Err(err) => {
            let refusal = PrintError::new(ErrorCode::BadArguments, err.render().to_string());
            println!("{}", refusal.to_json());
            return ExitCode::from(2);
        }
    };
    match run(cli.command) {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            println!("{}", err.to_json());
            ExitCode::from(1)
        }
    }
}

fn run(command: Command) -> Result<String, PrintError> {
    match command {
        Command::Pdf {
            document,
            input,
            fonts,
            profiles,
            output,
        } => {
            let doc = RenderDocument::from_json(&read_bounded(&document, MAX_DOCUMENT_BYTES)?)?;
            let inputs = Inputs {
                input_dir: input,
                fonts_dir: fonts,
                profiles_dir: profiles,
            };
            json(write_file(&doc, &inputs, &output)?.to_json())
        }
        Command::TagJpeg {
            list,
            input,
            profiles,
            output,
        } => {
            let list = TagList::from_json(&read_bounded(&list, MAX_LIST_BYTES)?)?;
            json(tag_files(&list, &input, &profiles, &output)?.to_json())
        }
        Command::Ground { request, input } => {
            let request = GroundRequest::from_json(&read_bounded(&request, MAX_REQUEST_BYTES)?)?;
            json(measure(&request, &input)?.to_json())
        }
    }
}

fn json(line: Result<String, serde_json::Error>) -> Result<String, PrintError> {
    line.map_err(|err| PrintError::new(ErrorCode::Io, format!("cannot write the report: {err}")))
}

/// The bytes of a file, refusing one longer than `limit` without reading past it.
fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, PrintError> {
    let io = |err: std::io::Error| {
        PrintError::new(
            ErrorCode::BadDocument,
            format!("cannot read the file: {err}"),
        )
        .file(path.to_string_lossy())
    };
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(io)?
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() as u64 > limit {
        return Err(PrintError::new(
            ErrorCode::BadDocument,
            format!("the file is longer than {limit} bytes"),
        )
        .file(path.to_string_lossy()));
    }
    Ok(bytes)
}
