//! NVML identity and sampling on a fake: the sampler tells the governor what others hold.

#![expect(
    clippy::unwrap_used,
    reason = "helper functions outside #[test] fns: a failed setup must fail the test"
)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use gpu_runtime::fake::{FakeNvml, FakeProbe};
use gpu_runtime::nvml::{NvmlDeviceInfo, NvmlReading};
use gpu_runtime::{
    EvictingGovernor, GpuError, GpuIdentity, GpuMetricsSink, GpuSample, ModelId, NvmlSampler,
    NvmlSource, VramBudget,
};

const UUID: &str = "GPU-aaaaaaaa-0000-0000-0000-000000000001";
const MIB: u64 = 1 << 20;

fn info() -> NvmlDeviceInfo {
    NvmlDeviceInfo {
        name: "Test Card".to_owned(),
        uuid: UUID.to_owned(),
        total_bytes: 8 * 1024 * MIB,
        compute_capability: (8, 6),
    }
}

#[derive(Default)]
struct Samples(Mutex<Vec<GpuSample>>);

impl GpuMetricsSink for Samples {
    fn record(&self, sample: &GpuSample) {
        self.0.lock().unwrap().push(*sample);
    }
}

fn governor() -> Arc<EvictingGovernor> {
    Arc::new(
        EvictingGovernor::new(
            VramBudget {
                budget_bytes: 1000 * MIB,
                headroom_bytes: 0,
                reserved_external_bytes: 100 * MIB,
            },
            Arc::new(FakeProbe::new(1000 * MIB, 1000 * MIB)),
        )
        .unwrap(),
    )
}

fn identity(nvml: &FakeNvml) -> GpuIdentity {
    GpuIdentity::query(Some(nvml as &dyn NvmlSource), UUID)
        .unwrap()
        .unwrap()
}

#[test]
fn the_card_is_identified_by_uuid_and_asked_nothing_else() {
    let nvml = FakeNvml::new(vec![info()]);
    let id = identity(&nvml);
    assert_eq!(
        (id.name.as_str(), id.total_mb, id.compute_capability),
        ("Test Card", 8192, (8, 6))
    );
    assert_eq!(nvml.asked(), vec![UUID.to_owned()]);
}

#[test]
fn an_unknown_uuid_refuses_to_guess_and_a_cpu_host_has_no_identity() {
    let nvml = FakeNvml::new(vec![info()]);
    let err = GpuIdentity::query(Some(&nvml as &dyn NvmlSource), "GPU-other").unwrap_err();
    assert!(
        matches!(err, GpuError::AmbiguousCard { visible: 1, .. }),
        "{err}"
    );
    assert_eq!(GpuIdentity::query(None, UUID).unwrap(), None);
}

#[test]
fn a_sample_tells_the_governor_what_other_processes_hold() {
    let nvml = Arc::new(FakeNvml::new(vec![info()]));
    let gov = governor();
    let sink = Arc::new(Samples::default());
    let sampler = NvmlSampler::new(
        nvml.clone(),
        &identity(&nvml),
        gov.clone(),
        sink.clone(),
        Duration::from_secs(1),
    );
    // 400 MiB used on the card, 100 MiB of it ours (listed in the process table).
    nvml.set_reading(NvmlReading {
        used_bytes: 400 * MIB,
        total_bytes: 1000 * MIB,
        utilization_percent: 150,
        own_bytes: Some(100 * MIB),
    });
    let sample = sampler.sample_once().unwrap();
    assert_eq!(sample.external_bytes, 300 * MIB);
    assert!(
        (sample.utilization - 1.0).abs() < f64::EPSILON,
        "clamped to 100 percent"
    );
    // 300 MiB held by others, 100 MiB declared: the budget shrinks by the 200 MiB beyond it.
    assert_eq!(gov.effective_budget(), 900 * MIB - 200 * MIB);
    assert_eq!(sink.0.lock().unwrap().len(), 1);
}

#[test]
fn a_process_nvml_does_not_list_counts_its_own_leases_as_its_use() {
    let nvml = Arc::new(FakeNvml::new(vec![info()]));
    let gov = governor();
    let sampler = NvmlSampler::new(
        nvml.clone(),
        &identity(&nvml),
        gov.clone(),
        Arc::new(Samples::default()),
        Duration::from_secs(1),
    );
    let _lease = gov.lease_weights(&ModelId::new("m"), 150 * MIB).unwrap();
    nvml.set_reading(NvmlReading {
        used_bytes: 250 * MIB,
        total_bytes: 1000 * MIB,
        utilization_percent: 0,
        own_bytes: None,
    });
    assert_eq!(sampler.sample_once().unwrap().external_bytes, 100 * MIB);
}

#[test]
fn a_failed_nvml_call_records_nothing() {
    let nvml = Arc::new(FakeNvml::new(vec![info()]));
    let sink = Arc::new(Samples::default());
    let sampler = NvmlSampler::new(
        nvml.clone(),
        &identity(&nvml),
        governor(),
        sink.clone(),
        Duration::from_secs(1),
    );
    assert!(
        matches!(sampler.sample_once(), Err(GpuError::Nvml { .. })),
        "no reading was set"
    );
    assert!(sink.0.lock().unwrap().is_empty());
}

#[test]
fn the_sampler_thread_samples_every_period_and_stops_on_request() {
    let nvml = Arc::new(FakeNvml::new(vec![info()]));
    nvml.set_reading(NvmlReading {
        used_bytes: 0,
        total_bytes: 1000 * MIB,
        utilization_percent: 0,
        own_bytes: Some(0),
    });
    let sink = Arc::new(Samples::default());
    let sampler = Arc::new(NvmlSampler::new(
        nvml.clone(),
        &identity(&nvml),
        governor(),
        sink.clone(),
        Duration::from_millis(5),
    ));
    let running = sampler.spawn().unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while sink.0.lock().unwrap().len() < 3 && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(running.stop(), "the thread ended cleanly");
    let after = sink.0.lock().unwrap().len();
    assert!(after >= 3, "{after} samples");
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(sink.0.lock().unwrap().len(), after, "no sample after stop");
}
