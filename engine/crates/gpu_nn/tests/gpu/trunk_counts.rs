//! What a trunk session asks of its engine and copies back, counted: a session of one batch runs
//! nothing at load, answers its first call with the plain pass and captures on the second; a
//! best-class read is one pinned copy. The stand-in engine is `trunk.rs`'s.
//!
//! Pending wave run, as `trunk.rs`:
//! `CUDAKIT_REQUIRE_GPU=1 cargo test -p gpu_nn --features kernels --test gpu -- trunk_counts`

use gpu_nn::net::cuda::{ContextKey, ReadMode};

use crate::device::open;
use crate::trunk::{
    C, Counts, MAX_BATCH, PER_IMAGE, ROWS, bytes, host_answer, map_a, map_b, on_card,
    session_counted,
};

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_session_of_one_batch_answers_its_first_call_with_its_first_pass_and_captures_on_the_second()
-> Result<(), cudakit::Error> {
    let runtime = open()?;
    let counts = Counts::default();
    let mut session = session_counted(
        &runtime,
        Some((1, f32::NAN)),
        (true, ReadMode::Pinned),
        (None, Some(2)),
        &counts,
    )
    .expect("the session loads");
    assert_eq!(counts.enqueues(), 0, "the load ran a pass nobody asked for");
    // the pass, the capture's own enqueue, then replays that never come back to the engine
    for (round, enqueues) in [1, 2, 2].into_iter().enumerate() {
        let a = map_a(round);
        let read = session
            .run(
                ContextKey { shape: 0, batch: 2 },
                &bytes(&a[..2 * PER_IMAGE]),
            )
            .expect("the batch it holds");
        assert_eq!(counts.enqueues(), enqueues, "round {round}");
        assert_eq!(read.flagged, [1], "round {round}: the guard ran");
        let want = host_answer(2, &a, &map_b(None));
        assert_eq!(read.rows.len(), want.len());
        for (g, w) in read.rows.iter().zip(&want) {
            assert!(
                (g - w).abs() <= 1e-5 * (1.0 + w.abs()),
                "round {round}: {g} against {w}"
            );
        }
    }
    let counts = Counts::default();
    let how = (false, ReadMode::Pinned);
    session_counted(&runtime, None, how, (None, None), &counts).expect("the session loads");
    assert_eq!(
        counts.enqueues(),
        2 * MAX_BATCH,
        "a session of every batch is captured at load"
    );
    Ok(())
}

#[test]
#[ignore = "needs a card: scripts/test/gpu_device_tests.sh runs it"]
fn a_best_read_copies_its_rows_and_flags_back_in_one_pinned_block() -> Result<(), cudakit::Error> {
    let runtime = open()?;
    let counts = Counts::default();
    let how = (true, ReadMode::Pinned);
    let mut session =
        session_counted(&runtime, None, how, (None, None), &counts).expect("the session loads");
    // a small batch first: the buffers it makes hold the larger one that follows
    for batch in [1, MAX_BATCH] {
        let (_input, parts) = on_card(&session, &map_a(0)[..batch * PER_IMAGE]);
        counts.copies.lock().expect("lock").clear();
        session
            .run_best_from_device(ContextKey { shape: 0, batch }, &parts, C)
            .expect("a best-class read");
        let want = (batch * ROWS * 8 + MAX_BATCH * 4) as u64;
        assert_eq!(
            *counts.copies.lock().expect("lock"),
            [want],
            "batch {batch}"
        );
    }
    Ok(())
}
