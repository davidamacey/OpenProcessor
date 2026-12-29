//! Text to the token numbers of the text towers, as the product computes them (`clip_text_tokens`
//! of `src/utils/cache.py`): one tokenizer, the cleaning for a tower that asks for it, and a row of
//! the tower's length. `tests/vision_tokens.rs` holds the numbers to the product's.

mod clean;

use tokenizers::{EncodeOptions, Encoding, Tokenizer};

use super::spaces::TextTower;

/// `tokenizer.json` of `openai/clip-vit-base-patch32` at the revision the product's image downloads
/// (`Dockerfile`), in the binary so that no file can be missing.
const TOKENIZER_JSON: &[u8] = include_bytes!("../../../../assets/clip/tokenizer.json");
/// The mark that ends every text; a cut row still ends with it.
const END_OF_TEXT: &str = "<|endoftext|>";

/// A text as a row of a tower.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tokens {
    /// The tower's `context_length` token numbers.
    pub ids: Vec<i64>,
    /// The text was longer than the tower reads and was cut.
    pub truncated: bool,
}

/// The tokenizer did not load, or refused a text.
#[derive(Debug, thiserror::Error)]
pub enum WordsError {
    /// The built-in file does not parse.
    #[error("the built-in tokenizer does not load")]
    Load(#[source] tokenizers::Error),
    /// The built-in file does not name the end mark.
    #[error("the built-in tokenizer has no end-of-text mark")]
    NoEndMark,
    /// A pattern of the cleaning does not compile.
    #[error("a pattern of the text cleaning does not compile")]
    Pattern(#[from] regex::Error),
    /// The tokenizer refused a text.
    #[error("a text could not be tokenized")]
    Encode(#[source] tokenizers::Error),
}

/// The loaded tokenizer. Load it once at start: reading the file takes real time.
pub struct Words {
    tokenizer: Tokenizer,
    end: i64,
    cleaner: clean::Cleaner,
    /// The texts turned into numbers so far: how a test sees that none was.
    #[cfg(feature = "test-support")]
    read: std::sync::atomic::AtomicUsize,
}

// `Tokenizer` has no `Debug`.
impl std::fmt::Debug for Words {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.debug_struct("Words").finish_non_exhaustive()
    }
}

impl Words {
    /// The texts turned into numbers so far.
    #[cfg(feature = "test-support")]
    pub(super) fn read(&self) -> usize {
        self.read.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Reads the built-in tokenizer.
    ///
    /// # Errors
    ///
    /// The file does not load (a build of `tokenizers` without `convert` or `regex` cannot read it),
    /// or a pattern of the cleaning does not compile.
    pub fn load() -> Result<Self, WordsError> {
        let tokenizer = tokenizers::from_bytes(TOKENIZER_JSON).map_err(WordsError::Load)?;
        let end = tokenizer
            .token_to_id(END_OF_TEXT)
            .ok_or(WordsError::NoEndMark)?;
        Ok(Self {
            tokenizer,
            end: i64::from(end),
            cleaner: clean::Cleaner::new()?,
            #[cfg(feature = "test-support")]
            read: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// `text` as a row of `tower`: the start mark, the words, the end mark, then the padding. A longer
    /// text is cut and keeps the end mark. The caller bounds the text's length
    /// (`op_vision_proto::limits::MAX_TEXT_BYTES`): the cleaning's time grows with its square.
    ///
    /// # Errors
    ///
    /// The tokenizer refuses the text.
    pub fn tokens(&self, text: &str, tower: &TextTower) -> Result<Tokens, WordsError> {
        #[cfg(feature = "test-support")]
        self.read.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let cleaned;
        let text = if tower.clean {
            cleaned = self.cleaner.clean(text);
            &cleaned
        } else {
            text
        };
        let mut ids: Vec<i64> = self
            .tokenizer
            .encode(text, &EncodeOptions::default())
            .wait()
            .map_err(WordsError::Encode)?
            .iter()
            .flat_map(Encoding::ids)
            .map(|&id| i64::from(id))
            .collect();
        let truncated = ids.len() > tower.context_length;
        if truncated {
            ids.truncate(tower.context_length);
            if let Some(last) = ids.last_mut() {
                *last = self.end;
            }
        }
        ids.resize(tower.context_length, tower.pad_id);
        Ok(Tokens { ids, truncated })
    }

    /// The text as a tower with cleaning reads it, for the tests that hold it to the product's.
    #[cfg(feature = "test-support")]
    pub fn cleaned(&self, text: &str) -> String {
        self.cleaner.clean(text)
    }
}
