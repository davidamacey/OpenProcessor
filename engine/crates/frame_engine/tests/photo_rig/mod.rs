//! What the device tests over the photo flow share (`classify_crops_device`, `obb_device`): the
//! flow on a card's side, with bounds wide enough for one small photo.

use std::sync::Arc;
use std::time::Duration;

use frame_engine::branches::ocr::ctc::CtcDecoder;
use frame_engine::colour::ColourStep;
use frame_engine::engine::Gpu;
use frame_engine::metrics::Metrics;
use frame_engine::photo::budget::{GpuBudget, HostDecodeBudget};
use frame_engine::photo::read::KeyedRoots;
use frame_engine::photo::{PhotoFlow, PhotoSettings};
use prometheus_client::metrics::gauge::Gauge;

/// The photo flow over `gpu`, one photo at a time, no derived files.
pub fn photo_flow(gpu: Gpu, metrics: Arc<Metrics>) -> PhotoFlow<Gpu, GpuBudget> {
    PhotoFlow {
        device: Arc::new(gpu),
        budget: GpuBudget::new(1, 1 << 30, 5.0, Gauge::default()),
        host: HostDecodeBudget::new(64 << 20, 5.0, Gauge::default()),
        settings: PhotoSettings {
            min_megapixels: 0.0,
            max_megapixels: 100.0,
            decoders: op_config::formats::decoders_of_setting(None).expect("every decoder"),
            budget_bytes: 1 << 30,
            budget_wait: Duration::from_secs(5),
            slab_wait: Duration::from_secs(5),
            window: 4 << 20,
            keyed: Arc::new(KeyedRoots::none()),
        },
        metrics,
        colour: ColourStep::new(2, Gauge::default()),
        dictionary: Arc::new(CtcDecoder::from_text("a\n")),
        derived: None,
    }
}
