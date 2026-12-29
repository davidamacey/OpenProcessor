//! A call's own queue delay: it matters while a batch of the model is in flight, where a photo
//! waits for company and a video's frame goes at once.

use gpu_runtime::Launched;

use super::*;

/// What a [`BehindModel`] holds and notes. A batch with a call for `output0` is held inside its
/// launch until the test releases it, so what the test sends meanwhile is queued when the runner
/// looks again, and is then in flight until it is waited for. Every other batch notes whether one
/// was still in flight when it was launched.
#[derive(Clone)]
struct Behind {
    entered: Sender<()>,
    release: Arc<Mutex<Receiver<()>>>,
    noted: Arc<Mutex<Vec<bool>>>,
}

struct BehindModel {
    behind: Behind,
    flying: bool,
}

impl Model<FakeDevice> for BehindModel {
    type Job = InferJob;
    type Key = ShapeKey;

    fn run(&mut self, batch: &Batch<InferJob, ShapeKey>) -> Result<Vec<Outputs>, Fault> {
        batch
            .items
            .iter()
            .map(|i| {
                answer(&spec(), rows(&i.item.inputs), &i.item.outputs)
                    .map_err(|e| Fault::Failed(e.to_string()))
            })
            .collect()
    }

    fn launch(
        &mut self,
        batch: &Batch<InferJob, ShapeKey>,
    ) -> Result<Launched<Self, InferJob, ShapeKey>, Fault> {
        if !batch.items.iter().any(|i| i.item.outputs == ["output0"]) {
            self.behind
                .noted
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(self.flying);
            return self.run(batch).map(Launched::Done);
        }
        let _ = self.behind.entered.send(());
        self.behind
            .release
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .recv_timeout(Duration::from_secs(5))
            .map_err(|e| Fault::Failed(e.to_string()))?;
        self.flying = true;
        Ok(Launched::Queued(Box::new(
            |model: &mut Self, batch: &Batch<InferJob, ShapeKey>| {
                model.flying = false;
                model.run(batch)
            },
        )))
    }
}

struct BehindBuilder(Behind);

impl ModelBuilder<FakeDevice> for BehindBuilder {
    type Model = BehindModel;

    fn build(&self, _ctx: &LoadContext<'_, FakeDevice>) -> Result<BehindModel, LoadError> {
        Ok(BehindModel {
            behind: self.0.clone(),
            flying: false,
        })
    }
}

/// `name` loaded as a metered [`BehindModel`] with `delay` as its queue delay; what it holds and
/// notes, with what says a batch is held and what releases it.
fn load_behind(c: &Card, name: &str, delay: Duration) -> (Behind, Receiver<()>, Sender<()>) {
    let (entered_tx, entered) = mpsc::channel();
    let (release, release_rx) = mpsc::channel();
    let behind = Behind {
        entered: entered_tx,
        release: Arc::new(Mutex::new(release_rx)),
        noted: Arc::new(Mutex::new(Vec::new())),
    };
    let mut cfg = batcher(8);
    cfg.max_queue_delay = delay;
    c.registry
        .load(
            &ModelId::new(name),
            Metered::new(
                BehindBuilder(behind.clone()),
                name,
                c.metrics.models.clone(),
            ),
            cfg,
        )
        .expect("the model loads");
    (behind, entered, release)
}

fn call_with(turn: CallTurn, outputs: &'static [&'static str]) -> InferCall<'static> {
    InferCall {
        model: "det",
        inputs: &[],
        outputs,
        deadline: deadline(),
        turn,
        suppression: CallSuppression::NONE,
    }
}

#[tokio::test]
async fn a_call_with_its_own_delay_does_not_wait_for_the_models() {
    let c = card();
    // a delay far longer than the test: the photo's cannot run out while it is queued
    let (behind, entered, release) = load_behind(&c, "det", Duration::from_secs(600));
    let video = CallTurn {
        owner: Some([9; 16]),
        class: TurnClass::Bulk,
        delay: Some(Duration::ZERO),
    };
    // a photo, then a video's frame, each sent while the batch ahead of it is being launched
    for turn in [CallTurn::default(), video] {
        let ahead = spawn_call(&c, "det");
        // the yield lets the spawned call queue itself
        tokio::task::yield_now().await;
        entered
            .recv_timeout(Duration::from_secs(5))
            .expect("the batch ahead is launching");
        let process = Arc::clone(&c.process);
        let call = tokio::spawn(async move { process.infer(call_with(turn, &["mask"])).await });
        tokio::task::yield_now().await;
        release.send(()).expect("the model waits");
        ahead.await.expect("joined").expect("answers");
        call.await.expect("joined").expect("answers");
    }
    assert_eq!(
        *behind.noted.lock().unwrap_or_else(PoisonError::into_inner),
        [false, true],
        "a photo waits behind the batch in flight; a zero-delay call goes at once"
    );
    let text = c.metrics.render();
    assert!(
        line_value(
            &text,
            "op_frame_engine_model_queue_wait_seconds_count{model=\"det\"}"
        ) >= 1.0,
        "{text}"
    );
}
