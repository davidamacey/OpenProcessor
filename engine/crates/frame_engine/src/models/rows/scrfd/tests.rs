//! The SCRFD forward pass launched and finished in two steps answers what its one-step pass answers.

use std::sync::{Arc, Mutex};

use gpu_nn::net::cuda::{DeviceSource, KeptRows};

use super::*;
use crate::models::rows::CompactRows;
use crate::models::wired::test_support::job_of;

/// Cells of a 64 x 64 input (8 x 8 + 4 x 4 + 2 x 2), 30 floats each.
const CELLS: usize = 84;

fn full(batch: usize) -> Vec<f32> {
    (0..batch * CELLS * 30)
        .map(|v| (v / (CELLS * 30)) as f32 + (v / 30 % CELLS) as f32 / 1000.0)
        .collect()
}

/// Every image of `batch` keeps cell 5 at the floor 0.3.
fn kept(batch: usize) -> (f32, Vec<ImageRows>) {
    let image = |k: usize| {
        ImageRows::Kept(KeptRows {
            ids: vec![5],
            values: (0..30).map(|j| k as f32 + j as f32 / 100.0).collect(),
        })
    };
    (0.3, (0..batch).map(image).collect())
}

/// A detector session over a fake stream: a launch queues the batch and its finish answers it;
/// `log` says what ran. With `compact` off it has no compact read.
struct Queuing {
    log: Arc<Mutex<Vec<String>>>,
    compact: bool,
}

impl Queuing {
    fn note(&self, what: String) {
        self.log.lock().expect("lock").push(what);
    }
}

impl RowsRun for Queuing {
    fn rows(&mut self, _: &[i64], batch: usize, _: &[DeviceSource]) -> Result<Vec<f32>, Fault> {
        self.note(format!("rows {batch}"));
        Ok(full(batch))
    }

    fn compact_rows(
        &mut self,
        _: &[i64],
        batch: usize,
        _: &[DeviceSource],
    ) -> Result<Option<(f32, Vec<ImageRows>)>, Fault> {
        self.note(format!("compact {batch}"));
        Ok(self.compact.then(|| kept(batch)))
    }

    fn launch_rows(
        &mut self,
        _: &[i64],
        batch: usize,
        _: &[DeviceSource],
    ) -> Result<Launch<Vec<f32>>, Fault> {
        self.note(format!("launch rows {batch}"));
        Ok(Launch::Queued(Pending::new(batch)))
    }

    fn finish_rows(&mut self, pending: Pending) -> Result<Vec<f32>, Fault> {
        let batch: usize = pending.take()?;
        self.note(format!("finish rows {batch}"));
        Ok(full(batch))
    }

    fn launch_compact(
        &mut self,
        _: &[i64],
        batch: usize,
        _: &[DeviceSource],
    ) -> Result<Option<Launch<CompactRows>>, Fault> {
        if !self.compact {
            return Ok(None);
        }
        self.note(format!("launch compact {batch}"));
        Ok(Some(Launch::Queued(Pending::new(batch))))
    }

    fn finish_compact(&mut self, pending: Pending) -> Result<CompactRows, Fault> {
        let batch: usize = pending.take()?;
        self.note(format!("finish compact {batch}"));
        Ok(kept(batch))
    }
}

fn spec_fn() -> ScrfdSpec {
    let manifest = faces_rs::manifest::Manifest::parse(include_str!(
        "../../../../../faces_rs/tests/fixtures/tiny_scrfd/model.json"
    ))
    .expect("the tiny detector's manifest");
    ScrfdSpec::from_manifest(&manifest).expect("its spec")
}

fn call(id: u64, images: i64, asks_cells: bool) -> InferJob {
    let mut job = job_of(id, &[images, 3, 64, 64], 0x1000 * id);
    job.outputs = if asks_cells {
        cells::NAMES.iter().map(|n| (*n).to_owned()).collect()
    } else {
        ["score_8", "bbox_8", "kps_8"]
            .iter()
            .map(|n| (*n).to_owned())
            .collect()
    };
    job
}

fn forward(compact: bool) -> (ScrfdForward<Queuing>, Arc<Mutex<Vec<String>>>) {
    let log = Arc::new(Mutex::new(Vec::new()));
    let run = Queuing {
        log: Arc::clone(&log),
        compact,
    };
    (ScrfdForward::new(run, spec_fn()), log)
}

fn data(outputs: &[Outputs]) -> Vec<Vec<Vec<u8>>> {
    outputs
        .iter()
        .map(|o| o.iter().map(|t| t.data.to_vec()).collect())
        .collect()
}

/// Launches `jobs`, checks nothing but the launch ran, finishes them and compares the answers
/// with the one-step pass's.
fn launched_equals_forward(
    forward: &mut ScrfdForward<Queuing>,
    log: &Mutex<Vec<String>>,
    jobs: &[&InferJob],
    (launched, finished, one_step): (&str, &str, &str),
) {
    let Launch::Queued(pending) = forward.launch(jobs).expect("launched") else {
        panic!("a session that queues is launched, not run to its answers");
    };
    assert_eq!(*log.lock().expect("lock"), [launched], "nothing waited for");
    let got = forward.finish(jobs, pending).expect("finished");
    let want = forward.forward(jobs).expect("one step");
    assert_eq!(*log.lock().expect("lock"), [launched, finished, one_step]);
    assert_eq!(data(&got), data(&want));
}

#[test]
fn a_launched_batch_of_calls_for_cells_queues_the_compact_read_and_answers_it_at_the_finish() {
    let (mut forward, log) = forward(true);
    let (a, b) = (call(1, 2, true), call(2, 1, true));
    launched_equals_forward(
        &mut forward,
        &log,
        &[&a, &b],
        ("launch compact 3", "finish compact 3", "compact 3"),
    );
}

#[test]
fn a_launched_batch_for_the_grid_queues_the_full_read_and_answers_it_at_the_finish() {
    let (mut forward, log) = forward(true);
    let (grid, compact) = (call(1, 1, false), call(2, 2, true));
    launched_equals_forward(
        &mut forward,
        &log,
        &[&grid, &compact],
        ("launch rows 3", "finish rows 3", "rows 3"),
    );
}

#[test]
fn a_session_with_no_compact_read_queues_the_full_read_for_a_call_for_cells() {
    let (mut forward, log) = forward(false);
    let a = call(1, 2, true);
    let Launch::Queued(pending) = forward.launch(&[&a]).expect("launched") else {
        panic!("queued");
    };
    let got = forward.finish(&[&a], pending).expect("finished");
    assert_eq!(
        *log.lock().expect("lock"),
        ["launch rows 2", "finish rows 2"]
    );
    let images = cells::read(&got[0]).expect("cells");
    assert_eq!(images.len(), 2);
    assert_eq!(
        images[1].values,
        full(2)[CELLS * 30..],
        "every cell of image two"
    );
}
