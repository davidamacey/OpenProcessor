//! A self-test of `gpu_frame` on a real GPU, for a coordinator's hold (lanes never run GPU code).
//! One line per check, `PASS` or `FAIL`; the exit status is non-zero when any check failed.
//!
//! ```text
//! CUDA_VISIBLE_DEVICES=2 gpu_frame_selftest --lanes 8 --jpeg a.jpg --jpeg b.jpg \
//!     [--nvjpeg-dir DIR] [--input-mib 64] [--cap-mib 4096]
//! ```

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use gpu_frame::{
    ByteCount, CancelToken, Context, DeviceCap, DeviceRange, FramePool, InputArena, Lanes,
    PinnedBuf, Stream,
};

struct Args {
    device: usize,
    lanes: usize,
    jpegs: Vec<PathBuf>,
    nvjpeg_dir: Option<PathBuf>,
    input_mib: usize,
    cap_mib: usize,
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        device: 0,
        lanes: 4,
        jpegs: Vec::new(),
        nvjpeg_dir: None,
        input_mib: 64,
        cap_mib: 4096,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        let number = |v: String| v.parse::<usize>().map_err(|e| format!("{v}: {e}"));
        match flag.as_str() {
            "--device" => a.device = number(value()?)?,
            "--lanes" => a.lanes = number(value()?)?,
            "--jpeg" => a.jpegs.push(value()?.into()),
            "--nvjpeg-dir" => a.nvjpeg_dir = Some(value()?.into()),
            "--input-mib" => a.input_mib = number(value()?)?,
            "--cap-mib" => a.cap_mib = number(value()?)?,
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(a)
}

#[derive(Default)]
struct Report {
    failed: usize,
}

impl Report {
    fn line(&mut self, name: &str, outcome: Result<String, String>) -> bool {
        match outcome {
            Ok(detail) => {
                println!("PASS {name}: {detail}");
                true
            }
            Err(e) => {
                println!("FAIL {name}: {e}");
                self.failed += 1;
                false
            }
        }
    }
}

/// Width, height, components, backend, pixel checksum of one decode.
type Seen = (u32, u32, u32, &'static str, u64);

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3)
    })
}

fn read_back(
    ctx: &Arc<Context>,
    stream: &Stream,
    src: &dyn DeviceRange,
) -> Result<Vec<u8>, String> {
    let mut host = PinnedBuf::new(ctx, src.byte_len()).map_err(|e| e.to_string())?;
    let pending = stream
        .copy_to_pinned(src, 0, &mut host, src.byte_len())
        .map_err(|e| e.to_string())?;
    pending
        .wait()
        .map(<[u8]>::to_vec)
        .map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("gpu_frame_selftest: {e}");
            return ExitCode::from(2);
        }
    };
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("gpu_frame_selftest: tokio runtime: {e}");
            return ExitCode::from(2);
        }
    };
    let started = Instant::now();
    let failed = runtime.block_on(run(args));
    println!(
        "{} check(s) failed in {:.1} s",
        failed,
        started.elapsed().as_secs_f64()
    );
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

async fn run(args: Args) -> usize {
    let mut r = Report::default();
    let ctx = match Context::new(args.device) {
        Ok(c) => c,
        Err(e) => {
            r.line("context", Err(e.to_string()));
            return r.failed;
        }
    };
    r.line(
        "context",
        (|| {
            let name = ctx.device_name().map_err(|e| e.to_string())?;
            let cc = ctx.compute_capability().map_err(|e| e.to_string())?;
            let bus = ctx.pci_bus_id().map_err(|e| e.to_string())?;
            Ok(format!(
                "device {} {name}, sm_{}{}, {bus}",
                args.device, cc.0, cc.1
            ))
        })(),
    );
    let (free_before, total) = ctx.memory_info().unwrap_or((0, 0));
    let cap = DeviceCap::new(args.cap_mib << 20);
    let host = Arc::new(ByteCount::default());
    let nvjpeg_device = Arc::new(ByteCount::default());
    let frames = match FramePool::new(&ctx, cap.clone()) {
        Ok(f) => f,
        Err(e) => {
            r.line("frame pool", Err(e.to_string()));
            return r.failed;
        }
    };
    decode_checks(&mut r, &args, &ctx, &frames, [&host, &nvjpeg_device]).await;
    region_checks(&mut r, &args, &ctx).await;
    r.line(
        "pool trim",
        frames
            .trim_idle()
            .map_err(|e| e.to_string())
            .and_then(|(before, after)| {
                let peak = frames.reserved_peak().map_err(|e| e.to_string())?;
                if after <= before && after < (64 << 20) {
                    Ok(format!(
                        "pool held {} MiB (peak {} MiB), {} MiB after the trim",
                        before >> 20,
                        peak >> 20,
                        after >> 20
                    ))
                } else {
                    Err(format!(
                        "held {} MiB before and {} MiB after the trim",
                        before >> 20,
                        after >> 20
                    ))
                }
            }),
    );
    let (free_after, _) = ctx.memory_info().unwrap_or((0, 0));
    r.line(
        "memory",
        Ok(format!(
            "cap peak {} MiB of {}, nvJPEG device peak {} MiB, pinned host peak {} MiB, device used by all processes {} MiB before and {} MiB after; per process: {}",
            cap.peak() >> 20,
            args.cap_mib,
            nvjpeg_device.peak() >> 20,
            host.peak() >> 20,
            (total - free_before) >> 20,
            (total - free_after) >> 20,
            nvidia_smi_for_this_process()
        )),
    );
    drop(frames);
    r.line(
        "counts return to zero",
        if cap.in_use() == 0 && host.in_use() == 0 && nvjpeg_device.in_use() == 0 {
            Ok("device cap 0 bytes, nvJPEG device 0 bytes, pinned host 0 bytes".into())
        } else {
            Err(format!(
                "device cap {} bytes, nvJPEG device {} bytes, pinned host {} bytes still counted",
                cap.in_use(),
                nvjpeg_device.in_use(),
                host.in_use()
            ))
        },
    );
    r.line(
        "context not lost",
        if ctx.is_lost() {
            Err("a sticky error was seen".into())
        } else {
            Ok("ok".into())
        },
    );
    r.failed
}

async fn decode_checks(
    r: &mut Report,
    args: &Args,
    ctx: &Arc<Context>,
    frames: &FramePool,
    [host, nvjpeg_device]: [&Arc<ByteCount>; 2],
) {
    let dir = args.nvjpeg_dir.as_deref();
    let lanes = match Lanes::new(frames, host, nvjpeg_device, args.lanes, dir) {
        Ok(l) => l,
        Err(e) => {
            r.line("lanes", Err(e.to_string()));
            return;
        }
    };
    let v = lanes.library_version();
    r.line(
        "lanes",
        Ok(format!(
            "{} lanes, nvJPEG {}.{}.{}",
            lanes.count(),
            v.0,
            v.1,
            v.2
        )),
    );
    let mut jobs = Vec::new();
    for path in &args.jpegs {
        let data = match std::fs::read(path) {
            Ok(d) => Bytes::from(d),
            Err(e) => {
                r.line(&format!("decode {}", path.display()), Err(e.to_string()));
                continue;
            }
        };
        // Each file once per lane, all queued at once, so every lane decodes concurrently.
        for _ in 0..args.lanes {
            match lanes.decode(data.clone(), &CancelToken::new()) {
                Ok(h) => jobs.push((path.clone(), h)),
                Err(e) => {
                    r.line("decode submit", Err(e.to_string()));
                }
            }
        }
    }
    let t0 = Instant::now();
    let mut seen: Vec<(PathBuf, Result<Seen, String>)> = Vec::new();
    for (path, job) in jobs {
        let outcome = match job.wait().await {
            Ok(Ok(d)) => {
                let stream = d.frame.buffer().stream().clone();
                read_back(ctx, &stream, &d.frame).map(|px| {
                    (
                        d.frame.width(),
                        d.frame.height(),
                        d.components,
                        d.backend.name(),
                        fnv1a(&px),
                    )
                })
            }
            Ok(Err(e)) => Err(e.to_string()),
            Err(e) => Err(e.to_string()),
        };
        seen.push((path, outcome));
    }
    let n = seen.len();
    for path in &args.jpegs {
        let runs: Vec<&Result<_, String>> = seen
            .iter()
            .filter(|(p, _)| p == path)
            .map(|(_, o)| o)
            .collect();
        let name = format!("decode {}", path.display());
        let outcome = match runs.first() {
            None => Err("not decoded".to_string()),
            Some(Err(e)) => Err(e.clone()),
            Some(Ok(first)) => {
                if runs.iter().all(|o| matches!(o, Ok(x) if x == first)) {
                    Ok(format!(
                        "{}x{} components {} backend {} pixel fnv1a {:016x}, identical on {} decodes",
                        first.0,
                        first.1,
                        first.2,
                        first.3,
                        first.4,
                        runs.len()
                    ))
                } else {
                    Err(format!("the {} decodes disagree: {runs:?}", runs.len()))
                }
            }
        };
        r.line(&name, outcome);
    }
    r.line(
        "decode throughput",
        Ok(format!(
            "{n} decodes and read-backs in {:.2} s",
            t0.elapsed().as_secs_f64()
        )),
    );
}

/// The input arena: one allocation and a slot of it, given back when dropped.
async fn region_checks(r: &mut Report, args: &Args, ctx: &Arc<Context>) {
    let region = match InputArena::new(ctx, args.input_mib << 20) {
        Ok(region) => region,
        Err(e) => {
            r.line("region", Err(e.to_string()));
            return;
        }
    };
    let slice = region.slice(1 << 20, Duration::from_secs(1)).await;
    let held = region.usage().in_use;
    drop(slice);
    r.line(
        "region",
        if held > 0 && region.usage().in_use == 0 {
            Ok(format!(
                "{} MiB, a slice taken and given back",
                args.input_mib
            ))
        } else {
            Err(format!(
                "{held} bytes held by the slice, {} after it was dropped",
                region.usage().in_use
            ))
        },
    );
}

fn nvidia_smi_for_this_process() -> String {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(out) = out else {
        return "nvidia-smi not available".into();
    };
    let pid = std::process::id().to_string();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| {
            let mut parts = l.split(',').map(str::trim);
            (parts.next() == Some(pid.as_str()))
                .then(|| format!("{} MiB (NVML via nvidia-smi)", parts.next().unwrap_or("?")))
        })
        .unwrap_or_else(|| {
            "this process not listed by nvidia-smi (a container hides host pids)".into()
        })
}
