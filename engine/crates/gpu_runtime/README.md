# gpu_runtime

The GPU runtime of the native engine: everything a model family needs from the card and nothing of
the product. It knows no frame, photo or wire type. It builds and its tests run on any machine: every
call into NVML or the CUDA driver sits behind a trait, and `fake` serves the tests.

| Module | What it is |
|---|---|
| `select`, `card`, `nvml` | Which card an ordinal is, proven by PCI bus id and UUID (never by index: CUDA numbers devices in `CUDA_DEVICE_ORDER`, NVML and nvidia-smi by bus). NVML identity and a sampler thread that tells the governor what other processes hold. |
| `cuda`, `device` | `CudaDevice`: the real backend on the device's primary context through `cudakit::cudarc`; the `DeviceBackend` trait the rest codes against. |
| `governor` | `EvictingGovernor`: one ledger of every leased byte against the card's budget, shrunk by what NVML sees others hold. A lease beyond it is refused with the arithmetic, never over-committed. It frees nothing; unloading is the registry's. |
| `staging` | `PinnedPool`: fixed page-locked blocks of one direction in the type (an upload block cannot be read), bounded waits, one counted path for every host-device copy. |
| `weights` | `WeightStore`: tensors from a mapped safetensors file, verified against the manifest's SHA-256 (a mismatch names both digests), resident once per content however many models carry them, freed with the last holder. |
| `planner`, `arena` | The memory planner packs a forward pass's activations by liveness ("greedy by size", as TensorFlow Lite and ONNX Runtime do); `ScratchArena` serves K slots of the planned size and leases them as one block. |
| `model`, `runner`, `unit`, `registry` | The contract a family implements (`Model`, `ModelBuilder`, `Job`), one OS thread per model behind a `gpu_sched` batcher, the out-of-memory rule (shrink once, retry once in pieces, then fail only that unit), and the registry: explicit load (budget-checked, hash-verified, warmed) and unload by draining leased calls. |
| `residency` | `ModelStatus`: a model's state, the reason its last load was refused and the calls holding it; the registry's read side for a repository index. The state machine is `gpu_sched`'s. |
| `plans`, `tune` | `PlanStore`: cuBLASLt plans (one fixed algorithm per product) started from, and saved to, a tune file keyed by library version and card model. |
| `graphs` | `GraphCache`, `CapturedGraph`: one captured CUDA graph per shape; the graph owns the buffers it was captured on. |
| `fake` | Test doubles: a device in host memory that counts live bytes and can refuse allocations, NVML, driver identity, memory probes, recorded events. |

## What is not here

No eviction policy (which model to unload is the caller's: preload, on demand and idle unload are
decided in Python and arrive as load and unload calls), no model code, no kernels (`gpu_nn`), no
KServe front (`frame_engine`).

## Owed on a card

`CudaDevice` (allocation, pinned copies), `PlanStore::open` and `plan`, `CapturedGraph::capture` and
the NVML library need a GPU; their GPU tier runs in a test wave. Everything else is tested here.

## Origin

`card`, `select`, `nvml`, `cuda`, `device`, `governor`, `staging`, `runner`, `registry` and `fake`
start from the sibling transcription project's `ot-engine-gpu` crate (release/v0.8.0 at 748d2d78e,
same owner, AGPL-3.0-or-later); each file's header lists what changed. The weight store, planner,
arena, plan store and graph cache are new.
