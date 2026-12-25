//! The name a model's runner thread has in the kernel: at most 15 bytes, cut between two
//! characters.

use super::{Arc, Batch, Duration, ModelId, ModelRunner, SystemClock, TestJob, core, mpsc};

/// The longest name a model's manifest may have: `frame_engine`'s `MAX_NAME_LEN`, of ASCII letters,
/// digits, `_`, `-` and `.`.
const LONGEST_NAME_BYTES: usize = 128;

/// The name of the runner thread of `model`, as the runtime set it and as the kernel keeps it.
fn set_and_kept_name(model: &str) -> (String, String) {
    let (tx, names) = mpsc::channel();
    let _runner = ModelRunner::spawn(
        ModelId::new(model),
        core(Duration::from_millis(1)),
        Arc::new(SystemClock),
        Duration::from_secs(5),
        // The setup runs on the runner's thread.
        move || {
            let set = std::thread::current().name().unwrap().to_owned();
            // an error when the kernel's cut split a character
            let kept = std::fs::read_to_string("/proc/thread-self/comm").unwrap();
            tx.send((set, kept.trim_end().to_owned())).unwrap();
            Ok(|_: Batch<TestJob, u32>| {})
        },
    )
    .unwrap();
    names.try_recv().unwrap()
}

#[test]
fn the_longest_model_name_is_cut_to_fifteen_bytes_before_the_kernel_would_cut_it() {
    let (set, kept) = set_and_kept_name(&"a".repeat(LONGEST_NAME_BYTES));
    assert_eq!(set, kept, "the kernel cut nothing");
    assert_eq!(kept.len(), 15, "{kept}");
    assert!(
        kept.starts_with('m') && kept.ends_with("-aaaaaaaaaaa"),
        "{kept}"
    );
}

/// The manifests take ASCII only, but a `ModelId` takes any string.
#[test]
fn a_character_of_two_bytes_is_never_split() {
    let (set, kept) = set_and_kept_name(&"\u{e9}".repeat(LONGEST_NAME_BYTES / 2));
    assert_eq!(set, kept, "the kernel cut nothing");
    // five characters fill ten of the eleven bytes after the number; the sixth would take two
    assert_eq!(kept.len(), 14, "{kept}");
    assert!(kept.ends_with("-\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}"), "{kept}");
}

#[test]
fn every_runner_thread_has_a_name_of_its_own_in_the_bytes_linux_keeps() {
    // Model folders of the repository: the first pair differs in the eleventh byte, the second
    // only past it.
    let models = [
        ("paddleocr_det_trt_uint8", "-paddleocr_d"),
        ("paddleocr_rec_trt_uint8", "-paddleocr_r"),
        ("pe_crop_encoder_112", "-pe_crop_enc"),
        ("pe_crop_encoder_168", "-pe_crop_enc"),
    ];
    let (comm_tx, comms) = mpsc::channel();
    let runners: Vec<_> = models
        .iter()
        .map(|(model, _)| {
            let comm_tx = comm_tx.clone();
            ModelRunner::spawn(
                ModelId::new(model),
                core(Duration::from_millis(1)),
                Arc::new(SystemClock),
                Duration::from_secs(5),
                // The setup runs on the runner's thread: the kernel's own name of it.
                move || {
                    comm_tx
                        .send(std::fs::read_to_string("/proc/thread-self/comm").unwrap())
                        .unwrap();
                    Ok(|_: Batch<TestJob, u32>| {})
                },
            )
            .unwrap()
        })
        .collect();
    let names: Vec<String> = comms
        .try_iter()
        .map(|comm: String| comm.trim_end().to_owned())
        .collect();
    assert_eq!(names.len(), models.len());
    for (name, (_, cut)) in names.iter().zip(models) {
        assert!(name.len() <= 15, "{name}");
        assert!(name.starts_with('m') && name.ends_with(cut), "{name}");
    }
    let distinct: std::collections::HashSet<&String> = names.iter().collect();
    assert_eq!(distinct.len(), names.len(), "{names:?}");
    for runner in runners {
        runner.shutdown(Duration::from_secs(5)).unwrap();
    }
}
