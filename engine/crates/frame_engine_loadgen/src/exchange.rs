//! What one photo's round trip is, whichever engine or models answer it, and the closed loop that
//! drives it. The loop knows nothing of gRPC: the engine client and the models-alone mode each
//! implement [`Exchange`], so the loop's arithmetic is tested against a fake and the client
//! against an in-process engine.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tokio::task::{JoinError, JoinHandle};
use tokio::time::Instant;

use crate::answers::{Answers, Digests};

/// How one photo ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The engine answered `status` `ok` and no branch failed. `route` is the decode route it
    /// reported; `bytes` the size of the answer on the wire.
    Ok {
        /// The decode route the engine reported.
        route: String,
        /// Size of the answer on the wire, in bytes.
        bytes: u64,
    },
    /// Anything else, under a key a reader can group by: `grpc:<CODE>`, `status:<photo status>`,
    /// `branch:<name>:<reason>`, `protocol:<what>`.
    Failed {
        /// The failure's group key.
        key: String,
    },
}

/// What one round trip gave back.
#[derive(Debug)]
pub struct Reply<A> {
    /// How the photo ended.
    pub outcome: Outcome,
    /// The answer to this photo; `None` when there is none (a refusal, a timeout, an answer
    /// that is not whole or is for another photo).
    pub answer: Option<A>,
}

/// One photo's round trip.
pub trait Exchange: Send + Sync + 'static {
    /// An answer as received, before it is digested.
    type Answer: Send + 'static;

    /// Send photo `index` of the list and wait for its answer.
    fn exchange(&self, index: usize) -> impl Future<Output = Reply<Self::Answer>> + Send;

    /// The digests of an answer. It is CPU work: the loop runs it on the blocking pool, after
    /// the photo's latency is taken.
    fn digests(answer: &Self::Answer) -> Digests;
}

/// The loop's shape: `in_flight` photos at all times, a warm-up that is not measured, then a
/// window that is.
#[derive(Debug, Clone, Copy)]
pub struct LoopConfig {
    /// Photos outstanding at all times.
    pub in_flight: usize,
    /// Length of the unmeasured warm-up.
    pub warmup: Duration,
    /// Length of the measured window.
    pub window: Duration,
    /// How many photos the list holds: the loop walks it round robin.
    pub list_len: usize,
}

/// Called at the two edges of the window, from the loop's own clock, so every counter a row
/// reads (CPU, model server statistics, load) is read at the instants the rate is measured over.
pub trait Probe: Send {
    /// Called once, when the warm-up ends and the window starts.
    fn window_open(&mut self) -> impl Future<Output = ()> + Send;
    /// Called once, when the window ends.
    fn window_close(&mut self) -> impl Future<Output = ()> + Send;
}

/// What the window held.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoopResult {
    /// Latencies in milliseconds of the photos that completed inside the window with `ok`.
    pub latencies_ms: Vec<f64>,
    /// Failures by key, for photos that completed inside the window.
    pub failures: BTreeMap<String, u64>,
    /// Failures that completed during the warm-up (reported, not measured).
    pub warmup_failures: u64,
    /// Photos that completed after the window closed (not counted anywhere else).
    pub after_window: u64,
    /// Photos that completed inside the window with `ok`, by the decode route the engine reported.
    pub routes: BTreeMap<String, u64>,
    /// Bytes of the answers to those photos, summed.
    pub response_bytes: u64,
    /// Every answered photo's digests, over the warm-up, the window and after it.
    pub answers: Answers,
    /// The window's length on the loop's clock.
    pub window_seconds: f64,
}

impl LoopResult {
    /// Photos that completed inside the window with `ok`.
    pub fn ok(&self) -> usize {
        self.latencies_ms.len()
    }

    /// Photos that completed inside the window and failed, over every key.
    pub fn failed(&self) -> u64 {
        self.failures.values().sum()
    }
}

struct Done {
    finished: Instant,
    latency: Duration,
    outcome: Outcome,
}

/// What one of the loop's tasks did: its photos, and the digests of their answers by list index.
type Driven = (Vec<Done>, Vec<(usize, Digests)>);

/// One of the `in_flight` tasks: send a photo, wait for the answer, send the next, until `close`.
///
/// Digesting runs one photo behind: an answer is hashed while the next photo is in flight, so it
/// holds no send back and is in no latency.
async fn drive<E: Exchange>(
    exchange: Arc<E>,
    next: Arc<AtomicUsize>,
    list_len: usize,
    close: Instant,
) -> Result<Driven, JoinError> {
    let mut done = Vec::new();
    let mut answers = Vec::new();
    let mut digesting: Option<(usize, JoinHandle<Digests>)> = None;
    while Instant::now() < close {
        let index = next.fetch_add(1, Ordering::Relaxed) % list_len;
        let sent = Instant::now();
        let reply = exchange.exchange(index).await;
        let finished = Instant::now();
        done.push(Done {
            finished,
            latency: finished - sent,
            outcome: reply.outcome,
        });
        let started = reply.answer.map(|answer| {
            let digest = tokio::task::spawn_blocking(move || E::digests(&answer));
            (index, digest)
        });
        if let Some((index, digest)) = std::mem::replace(&mut digesting, started) {
            answers.push((index, digest.await?));
        }
    }
    if let Some((index, digest)) = digesting {
        answers.push((index, digest.await?));
    }
    Ok((done, answers))
}

/// Run the closed loop. Each of `in_flight` tasks sends a photo, waits for the answer and sends
/// the next, so exactly `in_flight` are outstanding until the window closes. A photo counts in the
/// window by when it completed.
///
/// # Panics
///
/// Panics when an exchange task or a digest task panicked, so a defective instrument reports no
/// rate.
pub async fn run<E: Exchange, P: Probe>(
    exchange: Arc<E>,
    config: LoopConfig,
    probe: &mut P,
) -> LoopResult {
    let start = Instant::now();
    let open = start + config.warmup;
    let close = open + config.window;
    let next = Arc::new(AtomicUsize::new(0));
    let tasks: Vec<_> = (0..config.in_flight)
        .map(|_| {
            tokio::spawn(drive(
                Arc::clone(&exchange),
                Arc::clone(&next),
                config.list_len,
                close,
            ))
        })
        .collect();
    tokio::time::sleep_until(open).await;
    probe.window_open().await;
    let opened = Instant::now();
    tokio::time::sleep_until(close).await;
    probe.window_close().await;
    let closed = Instant::now();
    let mut result = LoopResult {
        window_seconds: (closed - opened).as_secs_f64(),
        ..LoopResult::default()
    };
    for task in tasks {
        // A panic in an exchange or a digest is a defect of the instrument: report no rate.
        let (done, answers) = task
            .await
            .and_then(std::convert::identity)
            .expect("an exchange task panicked");
        for (index, digests) in answers {
            result.answers.record(index, digests);
        }
        for d in done {
            if d.finished < open {
                if matches!(d.outcome, Outcome::Failed { .. }) {
                    result.warmup_failures += 1;
                }
            } else if d.finished >= close {
                result.after_window += 1;
            } else {
                match d.outcome {
                    Outcome::Ok { route, bytes } => {
                        result.latencies_ms.push(d.latency.as_secs_f64() * 1e3);
                        *result.routes.entry(route).or_default() += 1;
                        result.response_bytes += bytes;
                    }
                    Outcome::Failed { key } => *result.failures.entry(key).or_default() += 1,
                }
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Answers after a fixed delay; photo `fail_every`, 2 * `fail_every`, ... fail.
    struct Fake {
        delay: Duration,
        fail_every: usize,
        seen: Mutex<Vec<usize>>,
        outstanding: AtomicUsize,
        peak: AtomicUsize,
    }

    impl Fake {
        fn new(delay: Duration, fail_every: usize) -> Arc<Self> {
            Arc::new(Self {
                delay,
                fail_every,
                seen: Mutex::new(Vec::new()),
                outstanding: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
            })
        }
    }

    impl Exchange for Fake {
        type Answer = u8;

        fn digests(answer: &u8) -> Digests {
            Digests {
                discrete: [*answer; 32],
                all: [*answer; 32],
            }
        }

        async fn exchange(&self, index: usize) -> Reply<u8> {
            let now = self.outstanding.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(now, Ordering::SeqCst);
            self.seen.lock().unwrap().push(index);
            tokio::time::sleep(self.delay).await;
            self.outstanding.fetch_sub(1, Ordering::SeqCst);
            if self.fail_every > 0 && index % self.fail_every == self.fail_every - 1 {
                Reply {
                    outcome: Outcome::Failed {
                        key: "grpc:UNAVAILABLE".into(),
                    },
                    answer: None,
                }
            } else {
                Reply {
                    outcome: Outcome::Ok {
                        route: "gpu".into(),
                        bytes: 100,
                    },
                    answer: Some(1),
                }
            }
        }
    }

    #[derive(Default)]
    struct Marks {
        opened: Option<Instant>,
        closed: Option<Instant>,
    }

    impl Probe for Marks {
        async fn window_open(&mut self) {
            self.opened = Some(Instant::now());
        }
        async fn window_close(&mut self) {
            self.closed = Some(Instant::now());
        }
    }

    fn config(in_flight: usize, list_len: usize) -> LoopConfig {
        LoopConfig {
            in_flight,
            warmup: Duration::from_secs(2),
            window: Duration::from_secs(10),
            list_len,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_window_counts_completions_inside_it_and_nothing_else() {
        // 8 in flight, 100 ms each: 80 photos a second, 800 in a 10 s window
        let fake = Fake::new(Duration::from_millis(100), 0);
        let mut marks = Marks::default();
        let r = run(fake.clone(), config(8, 1000), &mut marks).await;
        assert_eq!(r.ok(), 800);
        assert_eq!(r.failed(), 0);
        assert!((r.window_seconds - 10.0).abs() < 1e-6);
        assert!((crate::arith::rate(r.ok(), r.window_seconds) - 80.0).abs() < 1e-6);
        assert_eq!(
            fake.peak.load(Ordering::SeqCst),
            8,
            "closed loop: never more than N"
        );
        assert_eq!(
            r.after_window, 8,
            "each lane's photo sent at 11.9 s completes at 12.0 s"
        );
        assert_eq!(r.routes["gpu"], 800);
        assert_eq!(r.response_bytes, 80_000);
        assert_eq!(
            r.answers.evidence(1000).photos,
            960,
            "every answer is kept: 152 in the warm-up, 800 in the window, 8 after"
        );
        let mut l = r.latencies_ms;
        assert!((crate::arith::percentile(&mut l, 99.0) - 100.0).abs() < 1.0);
    }

    #[tokio::test(start_paused = true)]
    async fn probe_edges_sit_on_the_warm_up_and_window_boundaries() {
        let fake = Fake::new(Duration::from_millis(100), 0);
        let mut marks = Marks::default();
        let t0 = Instant::now();
        let _ = run(fake, config(4, 10), &mut marks).await;
        assert_eq!(marks.opened.unwrap() - t0, Duration::from_secs(2));
        assert_eq!(marks.closed.unwrap() - t0, Duration::from_secs(12));
    }

    #[tokio::test(start_paused = true)]
    async fn failures_are_counted_by_key_and_are_not_in_the_rate() {
        // every 4th photo fails: with a 4-photo list, photo 3 each lap
        let fake = Fake::new(Duration::from_millis(100), 4);
        let mut marks = Marks::default();
        let r = run(fake, config(1, 4), &mut marks).await;
        assert_eq!(r.ok() + r.failed() as usize, 100);
        assert_eq!(r.failures["grpc:UNAVAILABLE"], 25);
        assert_eq!(r.ok(), 75);
        assert_eq!(
            r.answers.evidence(4).photos,
            3,
            "photo 3 was never answered"
        );
        assert_eq!(
            r.warmup_failures, 4,
            "photos 3, 7, 11 and 15 completed during the warm-up"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_run_that_saw_three_of_five_photos_has_no_combined_digest() {
        // 100 ms a photo, one in flight, 300 ms: photos 0, 1 and 2 are sent
        let fake = Fake::new(Duration::from_millis(100), 0);
        let mut marks = Marks::default();
        let short = LoopConfig {
            warmup: Duration::ZERO,
            window: Duration::from_millis(300),
            ..config(1, 5)
        };
        let r = run(fake, short, &mut marks).await;
        let evidence = r.answers.evidence(5);
        assert_eq!(
            (evidence.photos, evidence.list_photos, evidence.unstable),
            (3, 5, 0)
        );
        assert_eq!((evidence.discrete, evidence.all), (None, None));
        assert_eq!(r.answers.json_lines().lines().count(), 3);
    }

    #[tokio::test(start_paused = true)]
    async fn the_list_is_walked_round_robin_and_photos_finishing_after_close_are_not_counted() {
        // 3.7 s a photo against a 10 s window and 3 in flight: the last ones finish after close
        let fake = Fake::new(Duration::from_millis(3700), 0);
        let mut marks = Marks::default();
        let r = run(fake.clone(), config(3, 5), &mut marks).await;
        let seen = fake.seen.lock().unwrap().clone();
        assert_eq!(seen[..7], [0, 1, 2, 3, 4, 0, 1]);
        // each of 3 lanes completes at 3.7, 7.4 and 11.1 s (all inside 2..12 s), and its next
        // photo, sent at 11.1 s, would complete at 14.8 s
        assert_eq!((r.ok(), r.after_window), (9, 3));
    }
}
