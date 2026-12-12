//! The decode side does not wait for the card after a convert: the sink returns the convert's
//! completion for the decoder (which unmaps its surface when it is over) and waits for it itself
//! only when a later step of the frame fails and the frame is about to be unmapped.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use gpu_video::VideoError;
use gpu_video::session::ReadsDone;

use super::{Driver, blank, config, faces, frame};
use crate::video::analyser::{DeviceCall, FrontCard};
use crate::video::ring::Lease;
use crate::video::sampling::Geometry;
use crate::video::service::AnalyseError;
use crate::video::stage::{Answer, Halt, StageError};
use crate::video::test_support::{HostBuf, HostSlots, yolo};
use gpu_video::session::DecodedFrame;

/// A convert's completion that counts its host waits.
#[derive(Debug)]
struct Fake(Arc<AtomicU32>);

impl ReadsDone for Fake {
    fn is_done(&self) -> Result<bool, VideoError> {
        Ok(false)
    }

    fn wait(&self) -> Result<(), VideoError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

/// A card that hands a [`Fake`] back from every convert and fails its submit when told.
struct Queued {
    waits: Arc<AtomicU32>,
    converts: Arc<AtomicU32>,
    fail_submit: bool,
}

impl FrontCard for Queued {
    type Memory = HostSlots;

    fn memory(&self) -> Arc<HostSlots> {
        Arc::new(HostSlots::default())
    }

    fn convert(
        &mut self,
        _: &DecodedFrame,
        _: &Geometry,
        into: &mut HostBuf,
    ) -> Result<Option<Box<dyn ReadsDone>>, AnalyseError> {
        self.converts.fetch_add(1, Ordering::SeqCst);
        into.frame = Some(blank());
        Ok(Some(Box::new(Fake(Arc::clone(&self.waits)))))
    }

    fn submit(
        &mut self,
        _from: &Lease<HostSlots>,
        calls: &[DeviceCall<'_>],
        _halt: &Halt,
    ) -> Result<Vec<Answer>, StageError> {
        if self.fail_submit {
            return Err(StageError::Fault("the card refused the inputs".into()));
        }
        Ok(calls.iter().map(|_| Answer::given(Ok(yolo(&[])))).collect())
    }

    fn encode_still(
        &mut self,
        _from: &Lease<HostSlots>,
        _halt: &Halt,
    ) -> Result<Vec<u8>, AnalyseError> {
        Ok(vec![0xFF, 0xD8])
    }
}

fn driver(fail_submit: bool) -> (Driver, Arc<AtomicU32>, Arc<AtomicU32>) {
    let (waits, converts) = (Arc::default(), Arc::default());
    let card = Queued {
        waits: Arc::clone(&waits),
        converts: Arc::clone(&converts),
        fail_submit,
    };
    let d = Driver::new(card, config(0), &faces(false)).expect("an analyser");
    (d, waits, converts)
}

#[test]
fn a_shown_frame_returns_its_converts_completion_and_waits_for_nothing() {
    let (mut d, waits, converts) = driver(false);
    let reads = d.decode.frame(&frame()).expect("the frame");
    assert!(reads.is_some(), "the decoder holds the surface for it");
    assert_eq!(converts.load(Ordering::SeqCst), 1);
    assert_eq!(
        waits.load(Ordering::SeqCst),
        0,
        "no host wait on the decode side"
    );
}

#[test]
fn the_decode_side_counts_no_blocking_call_for_a_convert() {
    let (mut d, _, _) = driver(false);
    for pts in 0..3 {
        let f = DecodedFrame {
            pts_us: pts,
            ..frame()
        };
        d.decode.frame(&f).expect("the frame");
        d.track.next().expect("the ticket");
    }
    assert_eq!(
        d.decode.clock().blocking_calls(),
        0,
        "no still is due and the convert waits for nothing"
    );
}

#[test]
fn a_frame_before_the_start_is_not_converted_and_holds_no_surface() {
    let (mut d, _, converts) = driver(false);
    let early = DecodedFrame {
        pts_us: -1,
        ..frame()
    };
    assert!(d.decode.frame(&early).expect("skipped").is_none());
    assert_eq!(converts.load(Ordering::SeqCst), 0);
}

#[test]
fn a_failure_after_the_convert_waits_for_it_before_the_decoder_unmaps() {
    let (mut d, waits, _) = driver(true);
    let err = d.decode.frame(&frame()).expect_err("the submit fails");
    assert!(matches!(err, VideoError::Sink(_)), "{err:?}");
    assert_eq!(
        waits.load(Ordering::SeqCst),
        1,
        "the convert is waited for before the error reaches the decoder"
    );
}
