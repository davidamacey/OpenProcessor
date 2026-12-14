//! The pool of the tests that run the real ExifTool (`exiftool_real.rs`, `exiftool_inputs.rs`).

use std::sync::Arc;

use op_config::Env;
use op_media::exiftool::{ExifToolPool, ExifToolSettings};

/// The pool and how many reads to keep in flight: the pool's size, so no read is refused for load.
pub async fn real_pool() -> (Arc<ExifToolPool>, usize) {
    let settings = ExifToolSettings::from_env(&Env::from_process()).expect("settings");
    let width = settings.pool_size;
    let pool = ExifToolPool::start(settings)
        .await
        .expect("a real exiftool starts");
    (Arc::new(pool), width)
}
