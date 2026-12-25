//! Tests of the wired model: the groups a unit runs in, the inputs and rows it refuses by name,
//! the order of a launch and what a load leases.

use std::pin::pin;
use std::sync::Mutex;
use std::task::{Context, Waker};
use std::time::Duration;

use gpu_runtime::fake::{FakeDevice, FakeProbe};
use gpu_runtime::weights::HostTensor;
use gpu_runtime::{NoSink, PinnedPool, WeightStore};
use gpu_sched::{BatchItem, Class};

use super::super::job::Flight;
use super::super::rows::EmbedForward;
use super::test_support::{governor, governor_over, job_of, rows_of_run};
use super::*;

/// The arena a load leased is on the card as soon as its session allocates it: the rest of the
/// load, its weights first, is checked against the card as it is, not with the arena counted a
/// second time.
#[test]
fn an_arena_on_the_card_is_not_counted_a_second_time_by_the_rest_of_its_load() {
    const CARD: u64 = 16 << 10;
    const ARENA: u64 = 10 << 10;
    let probe = Arc::new(FakeProbe::new(CARD, CARD));
    let governor = governor_over(Arc::clone(&probe), CARD);
    let device = Arc::new(FakeDevice::new(CARD, CARD));
    let staging = Arc::new(PinnedPool::new(Arc::clone(&device), 64, 2).expect("staging"));
    let weights = Arc::new(WeightStore::new(
        Arc::clone(&device),
        Arc::clone(&governor),
        staging,
        Arc::new(NoSink),
        Duration::from_secs(1),
    ));
    let card = Arc::clone(&probe);
    let wiring = Wiring::<FakeDevice> {
        governor,
        max_batch: 4,
        open: Arc::new(move |ctx: &LoadContext<'_, FakeDevice>| {
            // a session's order: the arena goes on the card, it says so, then its weights
            card.set_free(CARD - ARENA);
            ctx.weights.workspace_allocated(ctx.id);
            ctx.weights
                .load_host(ctx.id, "w", &HostTensor::f32(&[0.0; 1024]))
                .map_err(LoadError::Weights)?;
            let forward = EmbedForward::new(rows_of_run(4).0, "image_embeddings");
            Ok(Box::new(forward) as Box<dyn Forward>)
        }),
    };
    let id = ModelId::new("m");
    let ctx = LoadContext {
        id: &id,
        weights: &weights,
        device: &device,
    };
    wiring.load(&ctx, ARENA).expect("the load fits the card");
}

/// A forward pass that records how many rows each run was given and refuses more than `limit`.
struct Counting {
    limit: usize,
    runs: Vec<usize>,
}

impl Forward for Counting {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let rows: usize = jobs
            .iter()
            .map(|j| usize::try_from(call_rows(&j.inputs)).expect("rows"))
            .sum();
        if rows > self.limit {
            return Err(Fault::Failed(format!(
                "a batch of {rows} on a session built for 1 to {}",
                self.limit
            )));
        }
        self.runs.push(rows);
        Ok(jobs.iter().map(|_| Vec::new()).collect())
    }
}

/// RR5 py-gpu: `scrfd_10g_bnkps` tables `input.1` as FP32 `[3, 640, 640]`, and its TensorRT
/// session (built with the uint8 prefix, like every engine) failed deep inside with "a device
/// input of Some(4915200) bytes ..., 1228800 bytes expected". The call is refused by name before
/// any session sees it, and only that call: the plane call batched beside it still runs.
#[test]
fn an_input_that_is_not_uint8_planes_is_refused_by_name_before_a_session_reads_it() {
    let planes = job_of(1, &[1, 3, 640, 640], 0x1000);
    let mut float = job_of(2, &[1, 3, 640, 640], 0x2000);
    float.inputs[0].name = "input.1".into();
    float.inputs[0].datatype = "FP32".into();
    float.inputs[0].len *= 4;
    let refused = first_inputs(&[&planes, &float]).expect_err("refused");
    assert!(
        matches!(&refused, Fault::Refused { job: 1, message }
            if message.contains("\"input.1\" is FP32") && message.contains("UINT8 image planes")),
        "{refused:?}"
    );
    let (parts, rows) = first_inputs(&[&planes]).expect("planes are read");
    assert_eq!((parts.len(), rows), (1, vec![1]));
}

#[test]
fn calls_of_many_rows_run_in_groups_the_session_was_built_for() {
    let shapes: [&[i64]; 5] = [&[3, 1], &[3, 1], &[3, 1], &[1, 1], &[2, 1]];
    let jobs: Vec<InferJob> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| job_of(i as u64, s, 0x1000 * (i as u64 + 1)))
        .collect();
    let refs: Vec<&InferJob> = jobs.iter().collect();
    let mut forward = Counting {
        limit: 4,
        runs: Vec::new(),
    };
    let answers = forward_in_groups(&mut forward, 4, &refs).expect("every group fits");
    assert_eq!(answers.len(), 5, "one answer per call, in order");
    assert_eq!(
        forward.runs,
        [3, 3, 4, 2],
        "no group above four rows, no call split"
    );
    let mut alone = Counting {
        limit: 2,
        runs: Vec::new(),
    };
    assert!(
        forward_in_groups(&mut alone, 2, &refs[..1]).is_err(),
        "a call above the limit by itself is the session's to refuse"
    );
}

#[test]
fn a_job_refused_in_a_later_group_is_named_by_its_place_in_the_whole_unit() {
    /// Refuses a call of one row, by its place in the group it was given.
    struct Picky;
    impl Forward for Picky {
        fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
            match jobs.iter().position(|j| call_rows(&j.inputs) == 1) {
                Some(job) => Err(Fault::Refused {
                    job,
                    message: "one row".to_owned(),
                }),
                None => Ok(jobs.iter().map(|_| Vec::new()).collect()),
            }
        }
    }
    let shapes: [&[i64]; 4] = [&[3, 1], &[3, 1], &[2, 1], &[1, 1]];
    let jobs: Vec<InferJob> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| job_of(i as u64, s, 0x1000 * (i as u64 + 1)))
        .collect();
    let refs: Vec<&InferJob> = jobs.iter().collect();
    // groups of at most four rows: [0], [1], [2, 3]; the refused call is the second of its group
    let refused = forward_in_groups(&mut Picky, 4, &refs);
    assert!(
        matches!(&refused, Err(Fault::Refused { job: 3, .. })),
        "{refused:?}"
    );
}

#[test]
fn rows_are_cut_per_job_and_a_wrong_buffer_is_refused() {
    let buffer = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let cut = split_rows(&buffer, &[1, 2], 2).expect("cuts");
    assert_eq!((cut[0], cut[1]), (&buffer[..2], &buffer[2..]));
    assert!(split_rows(&buffer, &[1, 1], 2).is_err());
    assert!(split_rows(&buffer, &[4], 2).is_err());
}

#[test]
fn tensors_are_little_endian_with_their_datatype() {
    let t = fp32("a", vec![1, 2], &[1.0, -2.0]);
    assert_eq!((t.datatype.as_str(), t.data.len()), ("FP32", 8));
    assert_eq!(&t.data[..4], &1.0f32.to_le_bytes());
    let t = int32("b", vec![2], &[7, -1]);
    assert_eq!(
        (t.datatype.as_str(), &t.data[4..]),
        ("INT32", &(-1i32).to_le_bytes()[..])
    );
}

/// A forward pass over a fake stream: it answers each call with a tensor of the rows it ran
/// with, and says in `log` when a pass was queued and when it was waited for.
struct FakeStream {
    log: Arc<Mutex<Vec<String>>>,
    queues: bool,
}

impl FakeStream {
    fn answer(rows: &[usize]) -> Vec<Outputs> {
        let total = i32::try_from(rows.iter().sum::<usize>()).expect("rows");
        rows.iter()
            .map(|_| vec![int32("out", vec![1], &[total])])
            .collect()
    }
}

impl Forward for FakeStream {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let rows: Vec<usize> = jobs
            .iter()
            .map(|j| usize::try_from(call_rows(&j.inputs)).expect("rows"))
            .collect();
        self.log.lock().unwrap().push(format!("forward {rows:?}"));
        Ok(Self::answer(&rows))
    }

    fn launch(&mut self, jobs: &[&InferJob]) -> Result<Launch, Fault> {
        if !self.queues {
            return self.forward(jobs).map(Launch::Done);
        }
        let rows: Vec<usize> = jobs
            .iter()
            .map(|j| usize::try_from(call_rows(&j.inputs)).expect("rows"))
            .collect();
        self.log.lock().unwrap().push(format!("launch {rows:?}"));
        Ok(Launch::Queued(Pending::new(rows)))
    }

    fn finish(&mut self, _jobs: &[&InferJob], pending: Pending) -> Result<Vec<Outputs>, Fault> {
        let rows: Vec<usize> = pending.take()?;
        self.log.lock().unwrap().push(format!("wait {rows:?}"));
        Ok(Self::answer(&rows))
    }
}

fn model_over(forward: FakeStream, max_rows: usize) -> WiredModel<FakeDevice> {
    let id = ModelId::new("m");
    let lease = governor(1 << 20).lease_workspace(&id, 1).expect("a lease");
    WiredModel {
        forward: Box::new(forward),
        max_rows,
        id,
        _lease: lease,
        _device: std::marker::PhantomData,
    }
}

/// A batch of calls of `rows` rows each, every one asking for `out`.
fn batch_of(rows: &[i64]) -> Batch<InferJob, ShapeKey> {
    let items = rows
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let shape = [n, 1];
            let bytes = usize::try_from(n).expect("rows");
            let span = InputSpan {
                name: "images".into(),
                datatype: "UINT8".into(),
                shape: shape.to_vec(),
                addr: 0x1000 * (i as u64 + 1),
                len: bytes,
                host: None,
            };
            let job = InferJob::new(i as u64, vec![span], vec!["out".to_owned()], None).0;
            BatchItem {
                item: job,
                rows: u32::try_from(n).expect("rows"),
                class: Class::Ingest,
                queued: std::time::Duration::ZERO,
            }
        })
        .collect();
    Batch {
        key: ShapeKey::of(&[]),
        items,
    }
}

fn values(outputs: &[Outputs]) -> Vec<Vec<u8>> {
    outputs.iter().map(|o| o[0].data.to_vec()).collect()
}

#[test]
fn a_single_group_batch_is_queued_and_its_outputs_are_cut_when_it_is_waited_for() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut model = model_over(
        FakeStream {
            log: Arc::clone(&log),
            queues: true,
        },
        4,
    );
    let batch = batch_of(&[1, 2]);
    let Launched::Queued(wait) = model.launch(&batch).expect("queued") else {
        panic!("a session that queues passes is launched, not finished");
    };
    assert_eq!(
        *log.lock().unwrap(),
        ["launch [1, 2]"],
        "nothing waited for yet"
    );
    let outputs = wait(&mut model, &batch).expect("waited for");
    assert_eq!(*log.lock().unwrap(), ["launch [1, 2]", "wait [1, 2]"]);
    assert_eq!(
        values(&outputs),
        values(
            &model
                .run(&batch)
                .expect("the same batch run to its answers")
        ),
        "the split pass answers what the one-step pass answers"
    );
}

#[test]
fn a_batch_of_several_groups_runs_to_its_answers_at_launch() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut model = model_over(
        FakeStream {
            log: Arc::clone(&log),
            queues: true,
        },
        4,
    );
    let batch = batch_of(&[3, 3]);
    assert!(matches!(
        model.launch(&batch).expect("run"),
        Launched::Done(_)
    ));
    assert_eq!(*log.lock().unwrap(), ["forward [3]", "forward [3]"]);
}

#[test]
fn a_session_that_does_not_queue_is_finished_at_launch() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut model = model_over(
        FakeStream {
            log: Arc::clone(&log),
            queues: false,
        },
        4,
    );
    assert!(matches!(
        model.launch(&batch_of(&[2])).expect("run"),
        Launched::Done(_)
    ));
    assert_eq!(*log.lock().unwrap(), ["forward [2]"]);
}

#[test]
fn a_call_with_a_wrong_input_size_is_refused_before_anything_is_queued() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut model = model_over(
        FakeStream {
            log: Arc::clone(&log),
            queues: true,
        },
        4,
    );
    let mut batch = batch_of(&[2]);
    batch.items[0].item.inputs[0].len += 1;
    assert!(model.launch(&batch).is_err());
    assert!(log.lock().unwrap().is_empty());
}

/// Whether the job of `flight` has started since this was last asked.
fn has_started(flight: &Flight) -> bool {
    pin!(flight.started())
        .poll(&mut Context::from_waker(Waker::noop()))
        .is_ready()
}

/// A call of `rows` rows and its flight.
fn watched(rows: i64) -> (InferJob, Arc<Flight>) {
    let mut span = job_of(0, &[rows, 1], 0x1000).inputs;
    let (job, _answer, flight) = InferJob::new(0, vec![span.remove(0)], vec!["out".into()], None);
    (job, flight)
}

#[test]
fn a_call_of_a_split_batch_starts_when_its_own_group_does() {
    /// Records, at each group, which calls of the batch have started so far.
    struct Watching {
        flights: Vec<Arc<Flight>>,
        started: Vec<bool>,
        at_group: Vec<Vec<bool>>,
    }
    impl Forward for Watching {
        fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
            for (flight, started) in self.flights.iter().zip(&mut self.started) {
                *started |= has_started(flight);
            }
            self.at_group.push(self.started.clone());
            Ok(jobs.iter().map(|_| Vec::new()).collect())
        }
    }
    let (jobs, flights): (Vec<InferJob>, Vec<Arc<Flight>>) =
        [3, 3, 1].map(watched).into_iter().unzip();
    let refs: Vec<&InferJob> = jobs.iter().collect();
    let mut forward = Watching {
        started: vec![false; flights.len()],
        flights,
        at_group: Vec::new(),
    };
    // groups of at most four rows: [0], [1, 2]
    forward_in_groups(&mut forward, 4, &refs).expect("every group runs");
    assert_eq!(
        forward.at_group,
        [vec![true, false, false], vec![true, true, true]]
    );
}

#[test]
fn a_call_starts_when_its_pass_is_queued_on_the_card_not_when_it_is_waited_for() {
    let mut model = model_over(
        FakeStream {
            log: Arc::new(Mutex::new(Vec::new())),
            queues: true,
        },
        4,
    );
    let mut batch = batch_of(&[2]);
    let (job, flight) = watched(2);
    batch.items[0].item = job;
    assert!(!has_started(&flight), "still queued");
    let Launched::Queued(_wait) = model.launch(&batch).expect("queued") else {
        panic!("a session that queues passes is launched, not finished");
    };
    assert!(has_started(&flight));
}
