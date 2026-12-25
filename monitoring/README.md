# Monitoring stack

Prometheus, Grafana, Loki and exporters for OpenProcessor and the frame engine
that runs its models. It is opt-in: the `monitoring` compose profile.

## Architecture

- **Prometheus**: Metrics collection and alerting (frame engine, GPU and system metrics)
- **Node Exporter**: System-level CPU, memory, and hardware metrics
- **Grafana**: Visualization dashboards
- **Loki**: Log aggregation
- **Alloy**: Log shipping agent (Grafana Alloy; replaced EOL Promtail)

## Quick Start

```bash
# Start the core stack plus monitoring (the monitoring services are in a compose profile)
docker compose --profile monitoring up -d   # or: make up-monitoring

# Check monitoring services
docker compose ps prometheus grafana loki alloy

# View logs
docker compose logs -f grafana
```

## Access Points

The compose profile, every monitoring service and its port override are in [Monitoring](../docs-site/docs/operations/monitoring.mdx); the dashboards and alert rules are below.

| Service | URL | Credentials |
|---------|-----|-------------|
| Grafana | http://localhost:4605 | admin / admin |
| Prometheus | http://localhost:4604 | - |
| Loki | http://localhost:4606 | - |

The API job is `api-py:4613/metrics`, scraped once inside the compose network; it already aggregates every API worker (multiprocess mode, `PROMETHEUS_MULTIPROC_DIR` on a tmpfs in compose). The API port refuses `/metrics`, so a person on the network cannot read it. The Rust front's own series (job `api-front`) are on `api:8001/metrics/front`, the internal listener that is never published.

## Dashboards

Six dashboards are provisioned on startup (list at the end of this file). Open Grafana at http://localhost:4605.

### OpenProcessor Frame Engine Dashboard (`engine-unified-dashboard.json`)

Model performance, GPU resources and system metrics in one place.

**Dashboard Layout:**

**Row 1: Service Overview (4 gauges)**

- Total Throughput (calls/s)
- Average Compute Time per call (ms)
- Queue Wait per call (s)
- GPU Usage (%)

**Row 2: System Overview (4 gauges)**

- System CPU Usage (%)
- System Memory Usage (%)
- System Load Average (1m)
- CPU Cores Count

**Row 3-6: Model Performance Analysis**

- Model Throughput Comparison (timeseries)
- Model Latency Comparison - Avg (timeseries)
- Model Performance Leaderboard (bar gauge)
- Average Batch Size by Model

**Row 7: Queue**

- Queue Time Comparison (timeseries)

**Row 9-12: GPU Resources**

- GPU Utilization % (timeseries)
- GPU Memory Usage - Used vs Total (timeseries)
- GPU Power Usage (watts)
- GPU Temperature (celsius)

**Row 13-14: System Resources**

- CPU Utilization by Mode - Stacked % chart (user, system, iowait, idle)
- System Memory Breakdown - Used, cached, buffers, available

**Perfect for:**

- Single-pane-of-glass monitoring (like btop + nvidia-smi + inference metrics)
- Production operations
- Real-time troubleshooting
- Performance optimization
- Resource capacity planning

**Note:** Dashboard is auto-provisioned on startup. Manual import from `monitoring/dashboards/engine-unified-dashboard.json` is only needed for updates.

## Alerts

Two alerting systems are configured:

### Prometheus alerts

Rules in `monitoring/alerts/engine-alerts.yml`, evaluated by Prometheus and shown at
`http://localhost:4604/alerts`. There is no Alertmanager, so they notify nobody.

### Grafana unified alerting

Rules in `monitoring/grafana-alerting.yml`, evaluated by Grafana and filed under the
`OpenProcessor Alerts` folder. **Nobody is notified until you configure a contact point.**
The two shipped contact points are named `unconfigured-default` and
`unconfigured-critical`: they post to `http://localhost:9999/...` (the Grafana container
itself, where nothing listens), so a firing alert shows in Grafana and its delivery fails
with a logged error. Replace the receivers (below).

**Alert Groups:**

| Group | Alerts |
|-------|--------|
| API Service Health | Error rate (5xx share of `http_request_duration_seconds_count`), slow response time |
| Frame Engine | Engine down, high latency, high queue wait |
| GPU Resources | High utilization, memory pressure, temperature (DCGM, `DCGM_FI_DEV_GPU_TEMP`) |
| System Resources | CPU, memory, load average |

There is no rule for per-model readiness: the engine exports no readiness gauge, so a rule on one could never fire. Use `GET /models/` for readiness and `GET /ready` for the database. A rule or dashboard panel may only read a series
listed as exported in `tests/test_monitoring_metrics.py`; that test also covers the Grafana
rules, so a rule on a series nothing exports fails the offline suite.

### Alert Thresholds

| Alert | Warning | Critical | Duration |
|-------|---------|----------|----------|
| API Error Rate | >5% | - | 2m |
| API P95 Latency | >500ms | - | 2m |
| Inference Latency | >100ms | >500ms | 2m / 1m |
| FP16 Fallback Rate | >1% of batches | - | 5m |
| GPU Utilization | >95% | - | 5m |
| GPU Memory | >90% | >95% | 5m / 2m |
| Queue Wait per call | >0.5s | - | 2m |
| System Memory | >90% | - | 5m |
| System CPU | >90% | - | 5m |
| System Load | >2.0/cpu | - | 5m |

### Configuring Notifications

Edit the receivers of the two contact points in `monitoring/grafana-alerting.yml` (the
file is provisioned read-only, so the Grafana UI cannot change them), then restart Grafana.
A real webhook needs only a new `url`. Slack and email, replacing the webhook receiver:

```yaml
# Slack notifications
- uid: slack-alerts
  type: slack
  settings:
    url: "${SLACK_WEBHOOK_URL}"
    recipient: "#alerts"

# Email notifications (also needs GF_SMTP_* set on the Grafana container)
- uid: email-alerts
  type: email
  settings:
    addresses: "ops@example.com"
```

`${SLACK_WEBHOOK_URL}` is read from the Grafana container's environment; the shipped
`docker-compose.yml` does not set it, so add it in a `docker-compose.override.yml`:

```yaml
services:
  grafana:
    environment:
      - SLACK_WEBHOOK_URL=https://hooks.slack.com/services/xxx
```

Once a receiver can deliver, rename its contact point (and the two names in `policies:`)
away from `unconfigured-`.

### Viewing Active Alerts

1. **Grafana Alerting**: http://localhost:4605/alerting/list
2. **Prometheus**: http://localhost:4604/alerts

## Logs with Loki

### Viewing Logs in Grafana

1. Go to **Explore** tab (compass icon)
2. Select **Loki** datasource
3. Use LogQL queries:

```logql
# All frame engine logs (job is frame-engine, fastapi or worker)
{job="frame-engine"}

# API logs
{job="fastapi"}

# Curation worker and segmenter logs
{job="worker"}

# Error lines only
{job="frame-engine"} |~ "(?i)error"

# Warnings or errors from the API
{job="fastapi"} |~ "(?i)warn|error"
```

### Log Correlation

Combine logs with metrics in the same dashboard:

1. Add a Log panel using Loki datasource
2. Add metric panels using Prometheus
3. Sync time ranges to correlate events

## Key Metrics Reference

### Throughput Metrics

```promql
# Calls per second by model
rate(op_frame_engine_model_inference_count_total[1m])

# Total throughput
sum(rate(op_frame_engine_model_inference_count_total[1m]))
```

### Latency Metrics

```promql
# Average compute time per call (ms)
1000 * rate(op_frame_engine_model_compute_seconds_total[1m])
  / rate(op_frame_engine_model_inference_count_total[1m])
```

The per-model time series are sums and counts, so these queries give means. The two histograms
below (rows per batch, queue wait) answer percentile questions.

### Batch Size Metrics

A batch counts rows, as a server's dynamic batcher does: a call of three images is three rows. The
histogram `op_frame_engine_model_batch_rows` has one observation per batch, so its count is the
batches run and its sum the rows.

```promql
# Average rows per batch
rate(op_frame_engine_model_batch_rows_sum[1m])
  / rate(op_frame_engine_model_batch_rows_count[1m])

# Share of batches of more than 8 rows
(rate(op_frame_engine_model_batch_rows_bucket{le="+Inf"}[1m])
  - rate(op_frame_engine_model_batch_rows_bucket{le="8"}[1m]))
  / rate(op_frame_engine_model_batch_rows_count[1m])

# Average calls per batch (a call can hold several rows)
rate(op_frame_engine_model_inference_count_total[1m])
  / rate(op_frame_engine_model_exec_count_total[1m])
```

### GPU Metrics (DCGM)

```promql
# GPU utilization percentage
DCGM_FI_DEV_GPU_UTIL

# GPU memory used (MiB)
DCGM_FI_DEV_FB_USED

# GPU memory percentage
100 * DCGM_FI_DEV_FB_USED / (DCGM_FI_DEV_FB_USED + DCGM_FI_DEV_FB_FREE)
```

### System Metrics (Node Exporter)

```promql
# CPU utilization percentage
(1 - avg(rate(node_cpu_seconds_total{mode="idle"}[1m]))) * 100

# Memory utilization percentage
(1 - (node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes)) * 100

# CPU cores count
count(count(node_cpu_seconds_total{mode="idle"}) by (cpu))

# Load average
node_load1
node_load5
node_load15

# Memory breakdown
node_memory_MemTotal_bytes
node_memory_MemAvailable_bytes
node_memory_Cached_bytes
node_memory_Buffers_bytes
```

### Queue Metrics

```promql
# Average wait of a call in the model batcher (s)
rate(op_frame_engine_model_queue_wait_seconds_sum[1m])
  / rate(op_frame_engine_model_queue_wait_seconds_count[1m])

# 95th percentile wait of a call (s)
histogram_quantile(0.95,
  sum by (le, model) (rate(op_frame_engine_model_queue_wait_seconds_bucket[5m])))
```

A call on an idle model starts at once; calls that arrive while the model works on a batch wait for
it and leave together. So a wait near zero is normal for a single photo or video, and a wait that
stays well above one batch's run time means calls queue behind more than one batch.

## Model Comparison Queries

### Compare throughput across models

```promql
rate(op_frame_engine_model_inference_count_total[1m])
```

### Find highest-throughput model

```promql
topk(3, rate(op_frame_engine_model_inference_count_total[5m]))
```

### Find lowest-latency model

```promql
topk(1,
  rate(op_frame_engine_model_compute_seconds_total[5m])
  / rate(op_frame_engine_model_inference_count_total[5m]))
```

## Troubleshooting

### Prometheus not scraping

```bash
# Check Prometheus targets
curl http://localhost:4604/api/v1/targets

# Check the scrape targets, the frame engine among them
curl http://localhost:4604/api/v1/targets
```

### Loki not receiving logs

```bash
# Check Alloy logs
docker compose logs alloy

# Verify Loki is ready
curl http://localhost:4606/ready
```

### Missing metrics in Grafana

1. Check datasource connection: **Configuration → Data Sources**
2. Verify query syntax in **Explore** tab
3. Check time range matches data availability
4. Ensure models are loaded and receiving requests

### Grafana shows "No data"

```bash
# Verify Prometheus is collecting metrics
curl http://localhost:4604/api/v1/query?query=up

# Check that the frame engine series exist
curl 'http://localhost:4604/api/v1/query?query=op_frame_engine_model_inference_count_total'

# Restart Grafana to reload datasources
docker compose restart grafana
```

## Advanced Features

### Custom Dashboards

Create custom panels in Grafana:

1. **Time series**: Line/area charts for trends
2. **Stat**: Single value with thresholds
3. **Gauge**: Current value with min/max
4. **Bar gauge**: Compare multiple models
5. **Table**: Detailed breakdowns
6. **Logs**: Integrated log viewer

### Data Retention

The compose file sets no retention flags, so Prometheus keeps its default (15 days). To
change it, add flags to the `prometheus` `command` in [docker-compose.yml](../docker-compose.yml):

```yaml
prometheus:
  command:
    - '--storage.tsdb.retention.time=30d'
    - '--storage.tsdb.retention.size=10GB'
```

### Performance Tips

1. **Use recording rules** for complex queries used in multiple dashboards
2. **Limit time ranges** to reduce query load
3. **Reduce scrape interval** if metrics aren't critical every 5s
4. **Set up remote write** for long-term storage (Thanos, Cortex, Mimir)

## Production Recommendations

For production deployments, consider:

- [x] Alert rules and severity routing are provisioned (Grafana unified alerting)
- [ ] Add notification channels (Slack, PagerDuty, email) - edit grafana-alerting.yml
- [ ] Add remote write to long-term storage
- [ ] Enable authentication for external access
- [ ] Set up backup for Grafana dashboards
- [ ] Monitor the monitoring stack itself
- [ ] Document runbooks for common alerts
- [ ] Create SLO dashboards for business metrics
- [ ] Add multi-node monitoring if scaling horizontally

## File Structure

```text
monitoring/
├── README.md                              # This file
├── prometheus.yml                         # Prometheus scrape config
├── grafana-datasources.yml               # Grafana datasources (Prometheus + Loki)
├── grafana-dashboards.yml                # Dashboard auto-provisioning config
├── grafana-alerting.yml                  # Grafana unified alerting rules & notifications
├── loki-config.yml                       # Loki log aggregation config
├── alloy-config.alloy                    # Grafana Alloy log shipping config
├── alerts/
│   └── engine-alerts.yml                 # Prometheus alert rules
└── dashboards/                           # Six dashboards, auto-loaded (list below)
```

## Available Metrics

### Frame engine metrics

Exposed by the frame engine on port 8002 inside the compose network (job `frame-engine`). Counters
end in `_total`; the seconds series are counters too, so divide their rates by the call count.

| Metric | Description |
|--------|-------------|
| `op_frame_engine_model_inference_count_total` | Calls a model answered, by model |
| `op_frame_engine_model_exec_count_total` | Batches a model ran |
| `op_frame_engine_model_queue_seconds_total` | Seconds calls waited in the batcher |
| `op_frame_engine_model_queue_wait_seconds` (histogram) | Seconds each call waited before its batch started |
| `op_frame_engine_model_batch_rows` (histogram) | Rows of each batch a model ran: count is batches, sum is rows |
| `op_frame_engine_model_compute_seconds_total` | Seconds batches ran |
| `op_frame_engine_model_fp16_non_finite_total` | Images whose FP16 pass reached a value that is not finite; each failed with `fp16_non_finite` |
| `op_frame_engine_model_loads_total`, `..._unloads_total` | Models made ready, unloaded |
| `op_frame_engine_model_load_seconds_total` | Seconds spent building models |
| `op_frame_engine_model_device_bytes` | Device bytes of weights leased to a model |
| `op_frame_engine_weight_store_bytes` | Bytes of weights resident, shared tensors once |
| `op_frame_engine_stage_seconds_total`, `..._stage_observations_total` | Time and count per pipeline stage |
| `op_frame_engine_overloads_total` | Requests refused because the engine was full |
| `op_frame_engine_video_frames_total{kind}` | Frames of finished video runs: `shown` (ticketed to the track side) and `detector` (a detector ran on it) |
| `op_frame_engine_video_stage_seconds_total{stage}`, `..._stage_calls_total{stage}` | Time and count per stage of a video's two threads (`vdec.*` decode thread, `vtrk.*` track thread); the rate of the seconds is the stage's busy share |
| `op_frame_engine_video_blocking_calls_total{thread}` | Host waits for the card, `dec` or `trk`; over the shown frames, the waits per frame |
| `op_frame_engine_video_decode_errors_total` | Pictures the decoder or the demuxer lost and the run went on without |
| `op_frame_engine_video_runs_total{outcome}` | Finished video runs by how they ended (`finished`, `cancelled`, `client_gone`, `idle`, `draining`, `busy`, `stopped`, `refused`, `fault`) |
| `op_frame_engine_video_slots_busy`, `..._lookahead` | Videos running now, and the detector frames each looks ahead with that many running (read at each scrape) |
| `op_frame_engine_video_ring_slots` | Shown-frame slots the ring of the run that ended last held at its end |

### GPU metrics (DCGM exporter)

| Metric | Description |
|--------|-------------|
| `DCGM_FI_DEV_GPU_UTIL` | GPU utilization (%) |
| `DCGM_FI_DEV_FB_USED`, `DCGM_FI_DEV_FB_FREE` | Framebuffer used and free (MiB) |
| `DCGM_FI_DEV_POWER_USAGE` | Power draw (W) |
| `DCGM_FI_DEV_GPU_TEMP` | GPU temperature (C) |

### System Metrics (Node Exporter)

Exposed by `node-exporter` on port 9100 inside the compose network (not published to the host; Prometheus scrapes it as `node-exporter:9100`):

| Metric | Description |
|--------|-------------|
| `node_cpu_seconds_total` | CPU time by mode (user, system, idle, iowait, etc.) |
| `node_memory_MemTotal_bytes` | Total system memory |
| `node_memory_MemAvailable_bytes` | Available system memory |
| `node_memory_Cached_bytes` | Cached memory |
| `node_memory_Buffers_bytes` | Buffer memory |
| `node_load1` | 1-minute load average |
| `node_load5` | 5-minute load average |
| `node_load15` | 15-minute load average |
| `node_disk_*` | Disk I/O metrics |
| `node_network_*` | Network interface metrics |

Query them in Prometheus (`http://localhost:4604`) or Grafana Explore.

## Provisioned dashboards (`monitoring/dashboards/`)

`overview.json`, `ingest-pipeline.json`, `api-curation.json`,
`engine-unified-dashboard.json`, `gpu-metrics-dashboard.json`, `logs.json`.
All carry the `openprocessor` tag and a links dropdown. Metric names are
pinned by `tests/test_monitoring_metrics.py`. See
`docs-site/docs/operations/monitoring.mdx` for what each panel uses.
