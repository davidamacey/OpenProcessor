# Benchmark tools

Method and measured numbers are in [docs/PERFORMANCE.md](../../docs/PERFORMANCE.md#benchmarking). This page lists the small
load tools; the larger harnesses of this folder carry a usage header each.

Every route except the probes needs an API key: `export OP_API_KEY=...` (Cropwright, Account, API keys). The make
targets and the tools below read it from the environment and stop without one. `curl` gets it as a header file on stdin
(`curl -H @-`), so it stays out of the process list; `ab` has no such option and takes it on its command line.

## Engine speed (`engine_speed/`)

The frame engine alone, photos and video, with a comparison of two passes:
[engine_speed/README.md](engine_speed/README.md).

## Text reading at FP16 against FP32

The two text networks through the running engine, on public photos. Run each arm with `ocr_precision_run.py` (FP32
three times, FP16 twice, the last run of each with `--reverse`), judge them with `ocr_precision_compare.py`, and make
the evidence rows with `ocr_precision_rows.py`. Each script's header holds its command line. The method and the four
sets are in
[`10_fp16_ocr_accuracy.md`](../../docs/design/v080_rust/33_engine_speed_review/10_fp16_ocr_accuracy.md). Keep the
answers under `artifacts_local/`: they hold the photos' text.

## Go ingest benchmarks (`ingest_go/`)

```bash
cd scripts/bench/ingest_go
go run -tags single ingest_benchmark.go -dir /path/to/images -workers 64
go run -tags batch ingest_benchmark_batch.go -dir /path/to/images -workers 16 -batch 32
```

`-dir` is a host folder of images. The key is read from `OP_API_KEY` (`-api-key` overrides it, but a flag value
shows in the process list). The log and the result JSON go to `-out` (default `.claude/tmp/bench_results`).

## Makefile targets

| Target | Description |
|--------|-------------|
| `make bench-quick` | Quick latency test of all endpoints |
| `make bench-detect` | Benchmark /detect with wrk (`wrk/detect.lua`) |
| `make bench-faces` | Benchmark /faces/recognize with ab |
| `make bench-embed` | Benchmark /embed/image with ab |
| `make bench-ingest` | Benchmark /ingest with ab |
| `make bench-search` | Benchmark /search/image with ab |

`BENCH_DURATION`, `BENCH_CLIENTS`, `BENCH_REQUESTS` and `TEST_IMAGE` override the defaults, for example
`BENCH_CLIENTS=64 make bench-faces`. Save results under `.claude/tmp/`, not in the tree.

## wrk

```bash
OP_API_KEY=... wrk -t4 -c64 -d30s -s scripts/bench/wrk/detect.lua http://localhost:4603/detect
```
