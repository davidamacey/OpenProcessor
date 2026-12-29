//! [`run_masks`] on a stub model: what reaches the model and how often, what each prompt answers, what is
//! refused.

#![expect(
    clippy::unwrap_used,
    reason = "clippy.toml allows unwrap only inside #[test] functions; the helpers panic on a broken stub"
)]

use std::cell::{Cell, RefCell};

use op_segment::{
    Detection, FoundMask, Kept, LOW_RES_SIDE, MAX_RUNS_PER_JOB, MAX_RUNS_PER_MASK, MaskJob,
    MaskOutcome, MaskPrompt, PointPrompt, PromptSpec, RgbImage, SQUARE_SIDE, SegmentError, Shape,
    SquareModel, TrackedMask, run_masks,
};

/// What the stub's model draws for one prompt. Sides are cells of the 288 grid, `[x0, y0, x1, y1)`.
#[derive(Clone, Copy)]
enum Seen {
    Rect([usize; 4]),
    /// A rectangle with a gap that the call for clicks fills and the call that fills nothing leaves open.
    Gap([usize; 4], [usize; 4]),
    /// Every other row of the grid: more runs than any real mask.
    Stripes,
    /// One row of the square.
    Line,
    Empty,
}

impl Seen {
    /// Whether the pixel (`x`, `y`) of a picture of `side` pixels is in the mask.
    fn covers(self, x: usize, y: usize, side: usize, filled: bool) -> bool {
        // the pixel's middle, in cells
        let cell = |v: usize| ((2 * v + 1) * LOW_RES_SIDE) / (2 * side);
        let inside = |[x0, y0, x1, y1]: [usize; 4]| {
            (x0..x1).contains(&cell(x)) && (y0..y1).contains(&cell(y))
        };
        match self {
            Self::Rect(rect) => inside(rect),
            Self::Gap(rect, gap) => inside(rect) && (filled || !inside(gap)),
            Self::Stripes => cell(y).is_multiple_of(2),
            Self::Line => y == 500 && (100..400).contains(&x),
            Self::Empty => false,
        }
    }

    fn mask(self, filled: bool) -> Vec<u8> {
        let mut mask: Vec<u8> = Vec::with_capacity(SQUARE_SIDE * SQUARE_SIDE);
        let mut drawn = (usize::MAX, false);
        for y in 0..SQUARE_SIDE {
            // the rows of one cell are alike, but for the line, which is one row of the square
            let like = ((2 * y + 1) * LOW_RES_SIDE / (2 * SQUARE_SIDE), y == 500);
            if like == drawn {
                mask.extend_from_within(mask.len() - SQUARE_SIDE..);
            } else {
                let row = (0..SQUARE_SIDE).map(|x| self.covers(x, y, SQUARE_SIDE, filled));
                mask.extend(row.map(u8::from));
            }
            drawn = like;
        }
        mask
    }
}

/// Draws the shapes in order from `shapes`, and `words` for any words (the last one for all that follow).
#[derive(Default)]
struct Stub {
    shapes: Vec<(Seen, f32)>,
    words: Vec<(Seen, f32)>,
    encode_fails: Cell<bool>,
    /// The first byte of each picture encoded.
    encoded: RefCell<Vec<u8>>,
    asked: RefCell<Vec<String>>,
    clicked: RefCell<Vec<Vec<Vec<PointPrompt>>>>,
    /// The objects of each call that fills nothing.
    unfilled: RefCell<Vec<Vec<Vec<PointPrompt>>>>,
}

impl Stub {
    fn shapes(shapes: Vec<(Seen, f32)>) -> Self {
        Self {
            shapes,
            ..Self::default()
        }
    }
}

impl SquareModel for Stub {
    type Embedding = u8;
    type Masks = Vec<u8>;

    fn encode(&self, square: &RgbImage) -> Result<u8, String> {
        assert_eq!((square.width(), square.height()), (1008, 1008));
        self.encoded.borrow_mut().push(square.data()[0]);
        if self.encode_fails.get() {
            return Err("allocate 138018816 bytes on the GPU".into());
        }
        Ok(square.data()[0])
    }

    fn detect(&self, embedding: &u8, text: &str) -> Result<(Vec<Detection>, Vec<u8>), String> {
        assert_eq!(self.encoded.borrow().last(), Some(embedding));
        self.asked.borrow_mut().push(text.into());
        if text == "zebracorn" {
            return Err("token \"zebracorn</w>\" not in vocab".into());
        }
        let instances = self
            .words
            .iter()
            .enumerate()
            .map(|(query, &(_, score))| Detection {
                score,
                bbox: [252.0, 126.0, 756.0, 378.0],
                query,
            })
            .collect();
        let masks = self.words.iter().flat_map(|(seen, _)| seen.mask(true));
        Ok((instances, masks.collect()))
    }

    fn click(
        &self,
        embedding: &u8,
        objects: &[&[PointPrompt]],
    ) -> Result<(Vec<f32>, Vec<u8>), String> {
        assert_eq!(self.encoded.borrow().last(), Some(embedding));
        let before: usize = self.clicked.borrow().iter().map(Vec::len).sum();
        let call = objects.iter().map(|o| o.to_vec()).collect();
        self.clicked.borrow_mut().push(call);
        let drawn = (before..before + objects.len())
            .map(|index| self.shapes[index.min(self.shapes.len() - 1)]);
        Ok((
            drawn.clone().map(|(_, overlap)| overlap).collect(),
            drawn.flat_map(|(seen, _)| seen.mask(true)).collect(),
        ))
    }

    fn click_unfilled(
        &self,
        square: &RgbImage,
        objects: &[Vec<PointPrompt>],
    ) -> Result<Vec<TrackedMask>, String> {
        assert_eq!((square.width(), square.height()), (1008, 1008));
        self.unfilled.borrow_mut().push(objects.to_vec());
        let gap = self
            .shapes
            .iter()
            .find(|(seen, _)| matches!(seen, Seen::Gap(..)));
        let seen = gap.unwrap_or(&self.shapes[0]).0;
        let low_res = (0..LOW_RES_SIDE * LOW_RES_SIDE)
            .map(|i| {
                let (x, y) = (i % LOW_RES_SIDE, i / LOW_RES_SIDE);
                if seen.covers(x, y, LOW_RES_SIDE, false) {
                    3.0
                } else {
                    -3.0
                }
            })
            .collect();
        let tracked = TrackedMask {
            present: true,
            overlap: 0.25,
            low_res,
            mask: seen.mask(false),
        };
        Ok(vec![tracked; objects.len()])
    }
}

const RECT: Seen = Seen::Rect([72, 36, 216, 108]);

fn shape(include: Vec<[f32; 2]>, exclude: Vec<[f32; 2]>) -> MaskPrompt {
    MaskPrompt::Shape(Shape { include, exclude })
}

/// An object of two clicks: it is answered from the embedding kept.
fn click() -> MaskPrompt {
    shape(vec![[0.5, 0.25], [0.4, 0.25]], vec![])
}

/// An object of one click: it is answered in one pass.
fn one_click() -> MaskPrompt {
    shape(vec![[0.5, 0.25]], vec![])
}

fn words(text: &str) -> MaskPrompt {
    MaskPrompt::Words(PromptSpec::new(text))
}

fn job(prompts: Vec<MaskPrompt>, display: (u32, u32)) -> MaskJob {
    MaskJob {
        square: vec![0; SQUARE_SIDE * SQUARE_SIDE * 3],
        display,
        prompts,
        want_runs: true,
        want_outline: true,
    }
}

/// One job on a model that has kept nothing.
fn run(model: &impl SquareModel, job: MaskJob) -> Result<Vec<MaskOutcome>, SegmentError> {
    run_masks(model, &mut Kept::default(), job)
}

fn found(outcome: &MaskOutcome) -> &FoundMask {
    match outcome {
        Ok(masks) if masks.len() == 1 => &masks[0],
        other => panic!("not one mask: {other:?}"),
    }
}

/// Whether the pixel at `point` of a display is in the mask of `runs`.
fn covered(runs: &[u32], (width, height): (u32, u32), [x, y]: [f32; 2]) -> bool {
    assert_eq!(runs.iter().sum::<u32>(), width * height);
    let at = (x * width as f32) as u32 * height + (y * height as f32) as u32;
    let mut end = 0;
    let run = runs.iter().position(|&run| {
        end += run;
        end > at
    });
    run.unwrap() % 2 == 1
}

#[test]
fn clicks_reach_the_model_in_the_squares_pixels_include_first() {
    let stub = Stub::shapes(vec![(RECT, 0.5)]);
    let asked = shape(vec![[0.5, 0.25], [0.25, 0.5]], vec![[1.0, 0.0]]);
    run(&stub, job(vec![asked], (640, 480))).unwrap();
    let point = |x, y, positive| PointPrompt::new(x, y, positive).unwrap();
    assert_eq!(
        stub.clicked.into_inner(),
        [[[
            point(504.0, 252.0, true),
            point(252.0, 504.0, true),
            point(1008.0, 0.0, false),
        ]]]
    );
}

#[test]
fn a_picture_is_encoded_once_however_many_jobs_ask_of_it() {
    let stub = Stub {
        shapes: vec![(RECT, 0.5)],
        words: vec![(RECT, 0.75)],
        ..Stub::default()
    };
    let mut kept = Kept::default();
    let mut on = |picture: u8, prompts| {
        let mut asked = job(prompts, (64, 48));
        asked.square[0] = picture;
        run_masks(&stub, &mut kept, asked).unwrap();
        stub.encoded.borrow().clone()
    };
    // words, then clicks, then both on one picture
    assert_eq!(on(7, vec![words("a bus")]), [7]);
    assert_eq!(on(7, vec![click()]), [7]);
    assert_eq!(on(7, vec![click(), words("a bus")]), [7]);
    // another picture takes its place, and the first is encoded again: one is kept, not two
    assert_eq!(on(8, vec![click()]), [7, 8]);
    assert_eq!(on(8, vec![click()]), [7, 8]);
    assert_eq!(on(7, vec![click()]), [7, 8, 7]);
}

#[test]
fn a_failed_encode_leaves_nothing_kept() {
    let stub = Stub::shapes(vec![(RECT, 0.5)]);
    let mut kept = Kept::default();
    let picture = |first: u8| {
        let mut asked = job(vec![click()], (64, 48));
        asked.square[0] = first;
        asked
    };
    run_masks(&stub, &mut kept, picture(1)).unwrap();
    stub.encode_fails.set(true);
    let error = run_masks(&stub, &mut kept, picture(2)).unwrap_err();
    assert_eq!(
        error.to_string(),
        "segmentation failed: the model failed on this picture"
    );
    stub.encode_fails.set(false);
    // neither the picture that failed nor the one before it is there
    run_masks(&stub, &mut kept, picture(2)).unwrap();
    assert_eq!(*stub.encoded.borrow(), [1, 2, 2]);
    stub.encode_fails.set(true);
    run_masks(&stub, &mut kept, picture(3)).unwrap_err();
    stub.encode_fails.set(false);
    run_masks(&stub, &mut kept, picture(2)).unwrap();
    assert_eq!(*stub.encoded.borrow(), [1, 2, 2, 3, 2]);
}

#[test]
fn an_exclude_point_that_was_painted_over_is_asked_again_without_filling() {
    let gap = Seen::Gap([72, 36, 216, 108], [140, 68, 148, 76]);
    let stub = Stub::shapes(vec![(RECT, 0.5), (gap, 0.5), (RECT, 0.5), (gap, 0.5)]);
    let display = (576, 576);
    let in_the_gap = [0.5, 0.25];
    let on_the_object = [0.3, 0.25];
    let answers = run(
        &stub,
        job(
            vec![
                shape(vec![on_the_object], vec![[0.9, 0.9]]),
                shape(vec![on_the_object], vec![[0.9, 0.9], in_the_gap]),
                click(),
                // the same gap, and nobody minds that it is filled
                shape(vec![on_the_object, [0.6, 0.25]], vec![]),
            ],
            display,
        ),
    )
    .unwrap();
    let clicks = stub.clicked.borrow();
    assert_eq!(clicks.len(), 1);
    assert_eq!(*stub.unfilled.borrow(), [[clicks[0][1].clone()]]);
    let runs = |i: usize| found(&answers[i]).runs.as_deref().unwrap();
    assert!(covered(runs(0), display, in_the_gap));
    assert!(!covered(runs(1), display, in_the_gap), "painted over");
    assert!(covered(runs(1), display, on_the_object));
    assert!(covered(runs(3), display, in_the_gap));
    let scores: Vec<f32> = answers.iter().map(|a| found(a).score).collect();
    assert_eq!(scores, [0.5, 0.25, 0.5, 0.5]);
}

#[test]
fn the_objects_of_one_click_are_asked_together_in_one_pass_and_the_others_from_the_embedding() {
    let gap = Seen::Gap([72, 36, 216, 108], [140, 68, 148, 76]);
    let stub = Stub {
        shapes: vec![(gap, 0.5)],
        words: vec![(RECT, 0.75)],
        ..Stub::default()
    };
    let display = (576, 576);
    // nothing but single clicks: the picture is not encoded for the next job, which may never come
    run(&stub, job(vec![one_click(); 17], display)).unwrap();
    let sizes: Vec<usize> = stub.unfilled.borrow().iter().map(Vec::len).collect();
    assert_eq!(sizes, [8, 8, 1]);
    assert!(stub.encoded.borrow().is_empty() && stub.clicked.borrow().is_empty());

    stub.unfilled.borrow_mut().clear();
    let prompts = vec![one_click(), click(), words("a bus"), one_click()];
    let answers = run(&stub, job(prompts, display)).unwrap();
    let point = PointPrompt::new(504.0, 252.0, true).unwrap();
    assert_eq!(*stub.unfilled.borrow(), [[[point], [point]]]);
    assert_eq!(stub.clicked.borrow().len(), 1);
    assert_eq!(stub.clicked.borrow()[0].len(), 1);
    let scores: Vec<f32> = answers.iter().map(|a| found(a).score).collect();
    assert_eq!(scores, [0.25, 0.5, 0.75, 0.25]);
    // one pass fills no hole
    let runs = |i: usize| found(&answers[i]).runs.as_deref().unwrap();
    assert!(!covered(runs(0), display, [0.5, 0.25]));
    assert!(covered(runs(1), display, [0.5, 0.25]));
}

#[test]
fn seventeen_shapes_make_three_calls_and_words_between_them_keep_their_place() {
    let overlap = |i: u8| f32::from(i) / 32.0;
    let stub = Stub {
        shapes: (0..17).map(|i| (RECT, overlap(i))).collect(),
        words: vec![(RECT, 0.75)],
        ..Stub::default()
    };
    let mut prompts = vec![click(); 17];
    prompts.insert(0, words("first"));
    prompts.insert(9, words("in the middle"));
    prompts.push(words("last"));
    let answers = run(&stub, job(prompts, (64, 48))).unwrap();
    let sizes: Vec<usize> = stub.clicked.borrow().iter().map(Vec::len).collect();
    assert_eq!(sizes, [8, 8, 1]);
    assert_eq!(*stub.asked.borrow(), ["first", "in the middle", "last"]);
    let scores: Vec<f32> = answers.iter().map(|a| found(a).score).collect();
    let mut expected: Vec<f32> = (0..17).map(overlap).collect();
    expected.insert(0, 0.75);
    expected.insert(9, 0.75);
    expected.push(0.75);
    assert_eq!(scores, expected);
}

#[test]
fn words_answer_the_best_first_with_the_detectors_box_and_runs_at_the_display_size() {
    let (wide, tall) = (Seen::Rect([0, 0, 288, 144]), Seen::Rect([0, 0, 72, 288]));
    let stub = Stub {
        words: vec![(wide, 0.6), (tall, 0.9), (wide, 0.55), (wide, 0.4)],
        ..Stub::default()
    };
    let spec = PromptSpec {
        max_candidates: 2,
        ..PromptSpec::new("a bus")
    };
    let answers = run(&stub, job(vec![MaskPrompt::Words(spec)], (40, 20))).unwrap();
    let candidates = answers[0].as_ref().unwrap();
    let scores: Vec<f32> = candidates.iter().map(|c| c.score).collect();
    assert_eq!(scores, [0.9, 0.6]);
    assert_eq!(candidates[0].bbox_norm, [0.25, 0.125, 0.75, 0.375]);
    // the left quarter: ten whole columns, then nothing
    assert_eq!(candidates[0].runs.as_deref(), Some(&[0, 200, 600][..]));
    // the upper half of each of the 40 columns
    let mut halves = vec![0];
    halves.extend([10; 80]);
    assert_eq!(candidates[1].runs.as_deref(), Some(&halves[..]));
    assert!(candidates.iter().all(|c| c.outline.is_some()));
}

#[test]
fn words_the_model_fails_on_fail_alone_without_its_text() {
    let stub = Stub {
        words: vec![(RECT, 0.75)],
        ..Stub::default()
    };
    let asked = vec![words("a bus"), words("zebracorn"), words("a car")];
    let answers = run(&stub, job(asked, (64, 48))).unwrap();
    found(&answers[0]);
    found(&answers[2]);
    let error = answers[1].as_ref().unwrap_err();
    assert!(matches!(error, SegmentError::Model(_)));
    assert!(!format!("{error} {error:?}").contains("zebra"), "{error:?}");
}

#[test]
fn an_empty_mask_of_a_click_is_no_candidate() {
    let stub = Stub::shapes(vec![(Seen::Empty, 0.9), (RECT, 0.9)]);
    let answers = run(&stub, job(vec![click(); 2], (640, 480))).unwrap();
    assert!(
        matches!(&answers[0], Ok(masks) if masks.is_empty()),
        "{:?}",
        answers[0]
    );
    found(&answers[1]);

    // the call that fills nothing says itself that the object is not there
    struct NotThere(Stub);
    impl SquareModel for NotThere {
        type Embedding = u8;
        type Masks = Vec<u8>;
        fn encode(&self, square: &RgbImage) -> Result<u8, String> {
            self.0.encode(square)
        }
        fn detect(&self, e: &u8, text: &str) -> Result<(Vec<Detection>, Vec<u8>), String> {
            self.0.detect(e, text)
        }
        fn click(&self, e: &u8, o: &[&[PointPrompt]]) -> Result<(Vec<f32>, Vec<u8>), String> {
            self.0.click(e, o)
        }
        fn click_unfilled(
            &self,
            s: &RgbImage,
            o: &[Vec<PointPrompt>],
        ) -> Result<Vec<TrackedMask>, String> {
            let mut tracked = self.0.click_unfilled(s, o)?;
            for mask in &mut tracked {
                mask.present = false;
            }
            Ok(tracked)
        }
    }
    let gap = Seen::Gap([72, 36, 216, 108], [140, 68, 148, 76]);
    let not_there = NotThere(Stub::shapes(vec![(gap, 0.9)]));
    let asked = shape(vec![[0.3, 0.25]], vec![[0.5, 0.25]]);
    let answers = run(&not_there, job(vec![asked], (640, 480))).unwrap();
    assert!(
        matches!(&answers[0], Ok(masks) if masks.is_empty()),
        "{:?}",
        answers[0]
    );
}

#[test]
fn the_box_of_a_click_is_the_bounds_of_the_runs_at_the_display_size() {
    let stub = Stub::shapes(vec![(RECT, 1.5)]);
    let (width, height) = (640_u32, 480_u32);
    let answers = run(&stub, job(vec![click()], (width, height))).unwrap();
    let mask = found(&answers[0]);
    let (mut at, mut xs, mut ys) = (0_u32, Vec::new(), Vec::new());
    for (i, &run) in mask.runs.as_ref().unwrap().iter().enumerate() {
        if i % 2 == 1 {
            for pixel in at..at + run {
                xs.push(pixel / height);
                ys.push(pixel % height);
            }
        }
        at += run;
    }
    assert_eq!(at, width * height);
    let edge =
        |v: Option<&u32>, past: u32, side: u32| f64::from(v.unwrap() + past) / f64::from(side);
    assert_eq!(
        mask.bbox_norm,
        [
            edge(xs.iter().min(), 0, width),
            edge(ys.iter().min(), 0, height),
            edge(xs.iter().max(), 1, width),
            edge(ys.iter().max(), 1, height),
        ]
    );
    // cells 72..216 by 36..108 of the 288 grid, to within a pixel
    for (got, want) in mask.bbox_norm.iter().zip([0.25, 0.125, 0.75, 0.375]) {
        assert!((got - want).abs() < 0.005, "{got} for {want}");
    }
    assert!((mask.score - 1.0).abs() < f32::EPSILON, "{}", mask.score);
    // the outline is traced on the square's byte mask: its corners are the rectangle's
    let outline = mask.outline.as_ref().unwrap();
    for corner in [[0.25, 0.125], [0.75, 0.375]] {
        assert!(
            outline
                .iter()
                .any(|p| (p[0] - corner[0]).abs() < 0.005 && (p[1] - corner[1]).abs() < 0.005),
            "{corner:?} not in {outline:?}"
        );
    }
}

#[test]
fn only_what_is_wanted_comes_back_and_a_line_has_no_outline() {
    let stub = Stub {
        shapes: vec![(Seen::Line, 0.5)],
        words: vec![(RECT, 0.75)],
        ..Stub::default()
    };
    let mut wanted = job(vec![click(), words("a bus")], (1008, 1008));
    let answers = run(&stub, wanted.clone()).unwrap();
    // a mask one pixel high: no polygon, still an answer
    let line = found(&answers[0]);
    assert!(line.runs.is_some() && line.outline.is_none());
    let matched = found(&answers[1]);
    assert!(matched.runs.is_some() && matched.outline.is_some());

    (wanted.want_runs, wanted.want_outline) = (false, false);
    for answer in &run(&stub, wanted).unwrap() {
        let mask = found(answer);
        assert_eq!((&mask.runs, &mask.outline), (&None, &None));
    }
}

/// The refusal of a job, which must not have reached the model.
fn refused(job: MaskJob) -> String {
    let stub = Stub::shapes(vec![(RECT, 0.5)]);
    let error = run(&stub, job).unwrap_err();
    assert!(stub.encoded.borrow().is_empty(), "the model was called");
    assert!(matches!(error, SegmentError::BadPrompt(_)), "{error:?}");
    format!("{error} {error:?}")
}

fn second(prompt: MaskPrompt) -> MaskJob {
    job(vec![click(), prompt], (640, 480))
}

#[test]
fn a_job_outside_the_limits_is_refused_before_the_model() {
    let spec = |max_candidates, min_score| {
        MaskPrompt::Words(PromptSpec {
            text: "a bus".into(),
            min_score,
            max_candidates,
        })
    };
    for (bad, said) in [
        (
            second(shape(vec![], vec![[0.5, 0.5]])),
            "prompt 1: no include point",
        ),
        (
            second(shape(vec![[0.5, 0.5]; 8], vec![[0.5, 0.5]; 7])),
            "prompt 1: more than 14 points",
        ),
        (second(words(" ")), "prompt 1: text_prompt is empty"),
        (second(words(&"x".repeat(513))), "prompt 1: text_prompt is"),
        (second(spec(0, 0.5)), "prompt 1: max_candidates"),
        (second(spec(129, 0.5)), "prompt 1: max_candidates"),
        (second(spec(4, f32::NAN)), "prompt 1: min_score"),
        (job(vec![], (640, 480)), "1 to 32 prompts"),
        (job(vec![click(); 33], (640, 480)), "1 to 32 prompts"),
        (job(vec![click()], (0, 480)), "display side"),
        (job(vec![click()], (640, 16_385)), "display side"),
        (
            MaskJob {
                square: vec![0; 12],
                ..job(vec![click()], (640, 480))
            },
            "the square is not 1008x1008",
        ),
    ] {
        let message = refused(bad);
        assert!(message.contains(said), "{message}");
    }
    // at the limits it runs
    let stub = Stub::shapes(vec![(RECT, 0.5)]);
    let full = shape(vec![[0.0, 1.0]; 7], vec![[1.0, 0.0]; 7]);
    let mut at_the_limits = job(vec![full; 32], (16_384, 1));
    at_the_limits.want_outline = false;
    run(&stub, at_the_limits).unwrap();
}

#[test]
fn no_refusal_holds_a_coordinate() {
    for value in [1.987_654, -0.987_654, f32::NAN, f32::INFINITY] {
        for bad in [
            second(shape(vec![[value, 0.123_456]], vec![])),
            second(shape(vec![[0.123_456, 0.5]], vec![[0.123_456, value]])),
        ] {
            let message = refused(bad);
            assert!(message.contains("prompt 1"), "{message}");
            for digits in ["987", "123", "NaN", "inf", "2003", "995", "124"] {
                assert!(!message.contains(digits), "{message}");
            }
        }
    }
}

/// How a [`Broken`] model answers clicks.
enum Fault {
    /// As sam3rs fails, with the click in its text.
    Fails,
    OneTooFew,
}

struct Broken(Fault);

impl SquareModel for Broken {
    type Embedding = ();
    type Masks = Vec<u8>;

    fn encode(&self, _: &RgbImage) -> Result<(), String> {
        Ok(())
    }

    fn detect(&self, (): &(), _: &str) -> Result<(Vec<Detection>, Vec<u8>), String> {
        unreachable!("no words are asked")
    }

    fn click(&self, (): &(), objects: &[&[PointPrompt]]) -> Result<(Vec<f32>, Vec<u8>), String> {
        match self.0 {
            Fault::Fails => Err("point (987.6, 123.4) has a non-finite coordinate".into()),
            Fault::OneTooFew => {
                let answered = objects.len() - 1;
                Ok((
                    vec![0.5; answered],
                    vec![1; answered * SQUARE_SIDE * SQUARE_SIDE],
                ))
            }
        }
    }

    fn click_unfilled(
        &self,
        _: &RgbImage,
        _: &[Vec<PointPrompt>],
    ) -> Result<Vec<TrackedMask>, String> {
        match self.0 {
            Fault::Fails => Err("point (987.6, 123.4) has a non-finite coordinate".into()),
            Fault::OneTooFew => Ok(vec![]),
        }
    }
}

#[test]
fn a_failed_call_fails_the_job_without_the_models_text() {
    for (fault, asked) in [
        (Fault::Fails, click()),
        (Fault::OneTooFew, click()),
        (Fault::Fails, one_click()),
        (Fault::OneTooFew, one_click()),
    ] {
        let error = run(&Broken(fault), job(vec![asked; 2], (640, 480))).unwrap_err();
        assert_eq!(
            error.to_string(),
            "segmentation failed: the model failed on this picture"
        );
        assert!(!format!("{error:?}").contains("987"), "{error:?}");
    }
}

/// The runs of [`Seen::Stripes`] on a square display of `side` pixels.
fn stripe_runs(side: u32) -> usize {
    let values: Vec<f32> = Seen::Stripes
        .mask(true)
        .iter()
        .map(|&v| if v == 0 { -0.5 } else { 0.5 })
        .collect();
    let grid = mask_outline::Grid {
        values: &values,
        width: SQUARE_SIDE,
        height: SQUARE_SIDE,
    };
    mask_outline::from_grid(grid, side, side, usize::MAX)
        .unwrap()
        .counts
        .len()
}

fn too_many_runs(outcome: &MaskOutcome) -> bool {
    matches!(outcome, Err(SegmentError::TooManyRuns))
}

#[test]
fn a_mask_with_too_many_runs_fails_alone() {
    assert!(stripe_runs(1000) > MAX_RUNS_PER_MASK);
    let stub = Stub {
        shapes: vec![(Seen::Stripes, 0.5), (RECT, 0.5)],
        words: vec![(RECT, 0.75), (Seen::Stripes, 0.75)],
        ..Stub::default()
    };
    let asked = vec![click(), click(), words("a bus")];
    let answers = run(&stub, job(asked, (1000, 1000))).unwrap();
    assert!(too_many_runs(&answers[0]), "{:?}", answers[0]);
    found(&answers[1]);
    assert!(too_many_runs(&answers[2]), "{:?}", answers[2]);
}

#[test]
fn the_runs_of_a_job_are_bounded_over_words_and_shapes_and_the_rest_of_it_fails() {
    let each = stripe_runs(900);
    assert!(each <= MAX_RUNS_PER_MASK);
    let fit = MAX_RUNS_PER_JOB / each;
    let stub = Stub {
        shapes: vec![(Seen::Stripes, 0.5)],
        words: vec![(Seen::Stripes, 0.75); 2],
        ..Stub::default()
    };
    let mut asked = vec![words("a bus")];
    asked.extend(vec![click(); fit]);
    let answers = run(&stub, job(asked.clone(), (900, 900))).unwrap();
    // the two masks of the words, and as many shapes as fit beside them
    assert_eq!(answers[0].as_ref().unwrap().len(), 2);
    for (i, answer) in answers.iter().enumerate().skip(1) {
        assert_eq!(too_many_runs(answer), i > fit - 2, "prompt {i}");
    }
    // runs that are not answered do not count
    let mut without = job(asked, (900, 900));
    without.want_runs = false;
    let answers = run(&stub, without).unwrap();
    assert!(answers.iter().all(Result::is_ok));
}
