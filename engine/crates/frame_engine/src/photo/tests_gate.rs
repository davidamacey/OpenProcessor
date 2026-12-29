//! The gate in front of each budget: a person's photo passes the bulk photos that wait, bulk photos
//! alone lose nothing by it, and no way out of a wait keeps a permit of either.

use gpu_frame::{CallTurn, TurnClass};
use tokio::sync::watch;
use tokio::task::JoinSet;

use super::admit::{FRAME_BYTES, held};
use super::*;
use crate::admission::FrameHold;

const KIB: u64 = 1024;

/// A wait no test comes to the end of.
const LONG: Duration = Duration::from_secs(60);

/// A wait of `allowed` from now on.
fn wait(allowed: Duration) -> AdmissionWait {
    AdmissionWait {
        deadline: Instant::now() + allowed,
        allowed,
    }
}

/// Lets every spawned task run as far as it gets.
async fn settle() {
    tokio::time::sleep(Duration::from_millis(20)).await;
}

/// Waits (bounded) until `reached`; `what` says for what.
async fn until(what: &str, reached: impl Fn() -> bool) {
    for _ in 0..6000 {
        if reached() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("never reached: {what}");
}

/// What every one of `photos` came to. Bounded: photos that wait for each other fail the test.
async fn all_of<T: 'static>(mut photos: JoinSet<T>) -> Vec<T> {
    let mut results = Vec::new();
    let all = async {
        while let Some(done) = photos.join_next().await {
            results.push(done.expect("no photo's task fails"));
        }
    };
    tokio::time::timeout(Duration::from_secs(50), all)
        .await
        .expect("every photo ends within 50 s: none waits for another for ever");
    results
}

fn turn(class: TurnClass) -> CallTurn {
    CallTurn {
        owner: Some([7; 16]),
        class,
        delay: None,
    }
}

/// A photo of `class` whose detector is called `model`, so its calls tell it from the others.
fn photo_as(class: TurnClass, model: &str) -> Photo {
    let clock = RequestClock::start(Instant::now(), 60.0);
    Photo {
        request: Arc::new(RequestState::new(clock).with_turn(turn(class))),
        ..photo(&FRAME.replace(r#""model": "det""#, &format!(r#""model": "{model}""#)))
    }
}

/// A flow whose photos wait as long as the test takes, with its decodes held until the flag is set.
fn held_bed(budget: u64, workers: u32) -> (Arc<Bed>, Arc<AtomicBool>) {
    let mut b = bed_with(64 * MIB, 4 * MIB, budget, workers);
    b.flow.settings.budget_wait = LONG;
    let decodes = Arc::new(AtomicBool::new(false));
    b.fake.set(|s| s.decode_gate = Some(Arc::clone(&decodes)));
    (Arc::new(b), decodes)
}

fn start(photos: &mut JoinSet<PhotoAnswer>, b: &Arc<Bed>, photo: Photo) {
    let b = Arc::clone(b);
    photos.spawn(async move { b.flow.process(photo).await.expect("answer") });
}

/// Which photo to run a photo of `class` is, when it comes last to one worker with a bulk photo in
/// work and five waiting.
async fn place_behind_bulk(class: TurnClass) -> usize {
    let (b, decodes) = held_bed(512 * MIB as u64, 1);
    let mut photos = JoinSet::new();
    for _ in 0..6 {
        start(&mut photos, &b, photo_as(TurnClass::Bulk, "det_bulk"));
        settle().await;
    }
    assert_eq!(b.flow.budget.workers_in_use(), 1);
    start(&mut photos, &b, photo_as(class, "det_last"));
    settle().await;
    decodes.store(true, Ordering::SeqCst);
    for answer in all_of(photos).await {
        assert_eq!(answer.status, "ok");
    }
    assert_released(&b).await;
    let detectors: Vec<String> = b
        .fake
        .calls()
        .into_iter()
        .map(|(model, _)| model)
        .filter(|model| model.starts_with("det_"))
        .collect();
    assert_eq!(detectors.len(), 7);
    let place = detectors.iter().position(|model| model == "det_last");
    place.expect("the last photo ran") + 1
}

#[tokio::test]
async fn an_interactive_photo_passes_the_waiting_bulk_photos() {
    assert_eq!(place_behind_bulk(TurnClass::Interactive).await, 2);
    assert_eq!(place_behind_bulk(TurnClass::Live).await, 2);
    assert_eq!(place_behind_bulk(TurnClass::Bulk).await, 7);
    assert_eq!(place_behind_bulk(TurnClass::Backfill).await, 7);
}

/// The order in which photos of `classes`, each coming after the one before it waits, are let into a
/// host budget that one of them fills.
async fn host_order(classes: &[TurnClass]) -> Vec<usize> {
    let host = Arc::new(HostDecodeBudget::new(8 * KIB, 60.0, Gauge::default()));
    let first = host.admit(8 * KIB, wait(LONG), TurnClass::Bulk).await;
    let order = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut photos = JoinSet::new();
    for (k, class) in classes.iter().copied().enumerate() {
        let (host, order) = (Arc::clone(&host), Arc::clone(&order));
        photos.spawn(async move {
            let permit = host.admit(8 * KIB, wait(LONG), class).await;
            order.lock().expect("order").push(k);
            drop(permit.expect("admitted"));
        });
        settle().await;
    }
    drop(first.expect("free"));
    all_of(photos).await;
    assert_eq!((host.bytes_in_use(), host.gate_in_use()), (0, (0, 0)));
    order.lock().expect("order").clone()
}

#[tokio::test]
async fn the_host_budget_lets_a_person_pass_and_a_bulk_photo_keep_its_place_among_people() {
    use TurnClass::{Bulk, Interactive};
    assert_eq!(
        host_order(&[Bulk, Bulk, Interactive, Interactive]).await,
        [2, 3, 0, 1]
    );
    // people who never pause: the bulk photo let through the gate behind them stands in their line
    let host = Arc::new(HostDecodeBudget::new(8 * KIB, 60.0, Gauge::default()));
    let person = host.admit(8 * KIB, wait(LONG), Interactive).await;
    let bulk = tokio::spawn({
        let host = Arc::clone(&host);
        async move { host.admit(8 * KIB, wait(LONG), Bulk).await.is_ok() }
    });
    settle().await;
    let later = tokio::spawn({
        let host = Arc::clone(&host);
        async move {
            let held = host.admit(8 * KIB, wait(LONG), Interactive).await;
            std::future::pending::<()>().await;
            drop(held);
        }
    });
    settle().await;
    drop(person.expect("free"));
    let admitted = tokio::time::timeout(Duration::from_secs(10), bulk).await;
    assert!(admitted.expect("before the later person").expect("joined"));
    later.abort();
}

#[tokio::test]
async fn the_gate_shrinks_with_the_frame() {
    let budget = Arc::new(GpuBudget::new(2, 10 * KIB, 60.0, Gauge::default()));
    let mut first = budget
        .admit(8 * KIB, wait(LONG), TurnClass::Bulk)
        .await
        .expect("free");
    assert_eq!(budget.gate_in_use(), (8 * KIB, 1));
    let second = tokio::spawn({
        let budget = Arc::clone(&budget);
        async move { budget.admit(6 * KIB, wait(LONG), TurnClass::Bulk).await }
    });
    settle().await;
    assert!(!second.is_finished(), "8 of 10 KiB are taken");
    first.shrink_to(3 * KIB);
    let second = tokio::time::timeout(Duration::from_secs(10), second)
        .await
        .expect("it fits once the first shrank")
        .expect("joined")
        .expect("admitted");
    assert_eq!(budget.bytes_in_use(), 9 * KIB);
    assert_eq!(budget.gate_in_use(), (9 * KIB, 2));
    drop(first);
    assert_eq!(budget.bytes_in_use(), 6 * KIB);
    assert_eq!(budget.gate_in_use(), (6 * KIB, 1));
    drop(second);
    assert_eq!((budget.workers_in_use(), budget.gate_in_use()), (0, (0, 0)));
}

/// Both budgets give all they have at once, so no permit is lost (the counts read what was granted,
/// not what is free).
async fn assert_whole(budget: &GpuBudget, host: &HostDecodeBudget) {
    assert_eq!((budget.bytes_in_use(), budget.workers_in_use()), (0, 0));
    assert_eq!(budget.gate_in_use(), (0, 0));
    assert_eq!((host.bytes_in_use(), host.gate_in_use()), (0, (0, 0)));
    for class in [TurnClass::Bulk, TurnClass::Interactive] {
        let now = wait(Duration::ZERO);
        let frame = budget.admit(budget.total_bytes(), now, class).await;
        assert!(frame.is_ok(), "the whole frame budget is free");
        let bytes = host.admit(host.total_bytes(), now, class).await;
        assert!(bytes.is_ok(), "the whole host budget is free");
    }
}

#[tokio::test]
async fn a_cancelled_wait_leaves_both_budgets_empty() {
    let budget = Arc::new(GpuBudget::new(1, 8 * KIB, 60.0, Gauge::default()));
    let host = Arc::new(HostDecodeBudget::new(8 * KIB, 60.0, Gauge::default()));
    let person = (
        budget
            .admit(8 * KIB, wait(LONG), TurnClass::Interactive)
            .await,
        host.admit(8 * KIB, wait(LONG), TurnClass::Interactive)
            .await,
    );
    let bulk = |allowed: Duration| {
        let (budget, host) = (Arc::clone(&budget), Arc::clone(&host));
        tokio::spawn(async move {
            tokio::join!(
                async {
                    let admitted = budget.admit(8 * KIB, wait(allowed), TurnClass::Bulk).await;
                    assert!(admitted.is_err(), "the person holds the frame budget");
                },
                async {
                    let admitted = host.admit(8 * KIB, wait(allowed), TurnClass::Bulk).await;
                    assert!(admitted.is_err(), "the person holds the host budget");
                }
            );
        })
    };
    let between = bulk(LONG);
    settle().await;
    let at_the_gate = bulk(LONG);
    settle().await;
    let taken = |by: u64| {
        assert_eq!(budget.gate_in_use(), (by * 8 * KIB, by));
        assert_eq!(host.gate_in_use(), (by * 8 * KIB, by));
    };
    taken(1);
    at_the_gate.abort();
    assert!(at_the_gate.await.expect_err("aborted").is_cancelled());
    taken(1);
    between.abort();
    assert!(between.await.expect_err("aborted").is_cancelled());
    taken(0);
    // the deadline ends a wait between the two as a cancel does
    bulk(Duration::from_millis(50)).await.expect("both refused");
    taken(0);
    drop(person);
    assert_whole(&budget, &host).await;
}

#[tokio::test]
async fn sixteen_of_32_bulk_photos_run_at_once() {
    // fifteen decoded frames and one photo's reserve: sixteen are in work together only when each has
    // given its decode's scratch back, in the gate as in the budget
    let (frame, reserve) = (held(FRAME_BYTES), held(FRAME_BYTES + 750 * 640 * 12));
    let whole = 15 * frame + reserve;
    let (b, decodes) = held_bed(whole, 16);
    let (calls, gate) = watch::channel(false);
    b.fake.set(|s| s.call_gate = Some(gate));
    let in_work = || (b.flow.budget.bytes_in_use(), b.flow.budget.workers_in_use());
    let mut photos = JoinSet::new();
    for _ in 0..32 {
        start(&mut photos, &b, photo_as(TurnClass::Bulk, "det"));
    }
    settle().await;
    let decoding = whole / reserve;
    assert_eq!(in_work(), (decoding * reserve, decoding));
    assert_eq!(b.flow.budget.gate_in_use(), in_work());
    decodes.store(true, Ordering::SeqCst);
    until("sixteen decoded photos in work", || {
        in_work() == (16 * frame, 16) && b.flow.budget.gate_in_use() == in_work()
    })
    .await;
    calls.send(true).expect("the calls wait");
    for answer in all_of(photos).await {
        assert_eq!(answer.status, "ok");
    }
    assert_released(&b).await;
}

#[tokio::test]
async fn a_photo_call_carries_its_owner_and_class() {
    let person = turn(TurnClass::Interactive);
    let clock = RequestClock::start(Instant::now(), 60.0);
    let of_a_person = Photo {
        request: Arc::new(RequestState::new(clock).with_turn(person)),
        ..photo(INGEST)
    };
    for (photo, want) in [(of_a_person, person), (photo(INGEST), CallTurn::default())] {
        let b = bed();
        b.flow.process(photo).await.expect("answer");
        let turns = b.fake.turns.lock().expect("turns").clone();
        let want: Vec<(String, CallTurn)> = ["det", "pe", "pe_crop"]
            .map(|model| (model.to_owned(), want))
            .into();
        assert_eq!(turns, want, "every round's calls");
    }
}

/// One photo of a storm: what it asks, how it ends its waits and how long it holds what it got.
/// Whether it was admitted to both.
async fn one_of_a_storm(k: u64, budget: &GpuBudget, host: &HostDecodeBudget) -> bool {
    let classes = [
        TurnClass::Bulk,
        TurnClass::Interactive,
        TurnClass::Bulk,
        TurnClass::Backfill,
        TurnClass::Live,
    ];
    let class = classes[usize::try_from(k % 5).expect("small")];
    // a fixed mix of sizes; every seventh photo has milliseconds to wait
    let mixed = k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
    let wait = wait(if k.is_multiple_of(7) {
        Duration::from_millis(mixed % 10)
    } else {
        LONG
    });
    let host_permit = if k.is_multiple_of(3) {
        None
    } else {
        match host.admit((mixed % 48 + 1) * KIB, wait, class).await {
            Ok(permit) => Some(permit),
            Err(_) => return false,
        }
    };
    let need = (mixed / 48 % 64 + 1) * KIB;
    let Ok(mut frame) = budget.admit(need, wait, class).await else {
        return false;
    };
    tokio::time::sleep(Duration::from_micros(mixed % 500)).await;
    drop(host_permit);
    frame.shrink_to(need / 3);
    tokio::time::sleep(Duration::from_micros(mixed % 900)).await;
    true
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_storm_of_mixed_photos_ends_and_loses_no_permit() {
    let budget = Arc::new(GpuBudget::new(4, 64 * KIB, 60.0, Gauge::default()));
    let host = Arc::new(HostDecodeBudget::new(48 * KIB, 60.0, Gauge::default()));
    let mut photos = JoinSet::new();
    for k in 0..600 {
        let (budget, host) = (Arc::clone(&budget), Arc::clone(&host));
        photos.spawn(async move {
            let photo = one_of_a_storm(k, &budget, &host);
            if k.is_multiple_of(11) {
                // its caller goes away, wherever it then is
                let left = Duration::from_millis(k % 13);
                drop(tokio::time::timeout(left, photo).await);
            } else if !photo.await {
                assert_eq!(k % 7, 0, "photo {k} had a minute to wait");
            }
        });
    }
    all_of(photos).await;
    assert_whole(&budget, &host).await;
}
