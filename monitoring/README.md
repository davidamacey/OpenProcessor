# Monitoring stack

Prometheus, Grafana, Loki and exporters for OpenProcessor and the NVIDIA Triton
Inference Server under it. It is opt-in: the `monitoring` compose profile.

## Architecture

- **Prometheus**: Metrics collection and alerting (Triton + System metrics)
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
| Triton Metrics | http://localhost:4602/metrics | - |

The API job is `api-py:4613/metrics`, scraped once inside the compose network; it already aggregates every API worker (multiprocess mode, `PROMETHEUS_MULTIPROC_DIR` on a tmpfs in compose). The API port refuses `/metrics`, so a person on the network cannot read it. The Rust front's own series (job `api-front`) are on `api:8001/metrics/front`, the internal listener that is never published.

## Dashboards

Six dashboards are provisioned on startup (list at the end of this file). Open Grafana at http://localhost:4605.

### OpenProcessor Triton Dashboard (`triton-unified-dashboard.json`)

Model performance, GPU resources and system metrics in one place.

**Dashboard Layout:**

**Row 1: Service Overview (5 gauges)**

- Total Throughput (req/s)
- Average Latency (ms)
- Queue Time (µs)
- Pending Requests
- GPU Usage (%)

**Row 2: System Overview (4 gauges)**

- System CPU Usage (%)
- System Memory Usage (%)
- System Load Average (1m)
- CPU Cores Count

**Row 3-6: Model Performance Analysis**

- Model Throughput Comparison (timeseries)
- Model Latency Comparison - Avg, P95, P99 (timeseries)
- Model Performance Leaderboard (bar gauge)
- Average Batch Size by Model

**Row 7-8: Queue & Errors**

- Queue Time Comparison (timeseries)
- Pending Requests by Model
- Failed Requests by Model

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

**Note:** Dashboard is auto-provisioned on startup. Manual import from `monitoring/dashboards/triton-unified-dashboard.json` is only needed for updates.

## Alerts

Two alerting systems are configured:

### Prometheus alerts

Rules in `monitoring/alerts/triton-alerts.yml`, evaluated by Prometheus and shown at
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
| Triton Inference Server | Server down, high latency, high queue |
| GPU Resources | High utilization, memory pressure, temperature (DCGM, `DCGM_FI_DEV_GPU_TEMP`) |
| System Resources | CPU, memory, load average |

There is no rule for per-model readiness: Triton does not
export `nv_model_ready_state`, so a rule on it could never fire. Use `GET /models/` for readiness and `GET /health` for the database. A rule or dashboard panel may only read a series
listed as exported in `tests/test_monitoring_metrics.py`; that test also covers the Grafana
rules, so a rule on a series nothing exports fails the offline suite.

### Alert Thresholds

| Alert | Warning | Critical | Duration |
|-------|---------|----------|----------|
| API Error Rate | >5% | - | 2m |
| API P95 Latency | >500ms | - | 2m |
| Inference Latency | >100ms | >500ms | 2m / 1m |
| Failure Rate | >1% | >5% | 2m / 1m |
| GPU Utilization | >95% | - | 5m |
| GPU Memory | >90% | >95% | 5m / 2m |
| Queue Depth | >50 | - | 2m |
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
# All Triton logs (job is triton, fastapi or worker)
{job="triton"}

# API logs
{job="fastapi"}

# Curation worker and segmenter logs
{job="worker"}

# Error lines only
{job="triton"} |~ "(?i)error"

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
# Requests per second by model
rate(nv_inference_request_success[1m])

# Total throughput
sum(rate(nv_inference_request_success[1m]))
```

### Latency Metrics

```promql
# Average inference latency (ms)
rate(nv_inference_compute_infer_duration_us[1m])
  / rate(nv_inference_request_success[1m]) / 1000

# P95 latency
histogram_quantile(0.95,
  rate(nv_inference_request_duration_us_bucket[1m])) / 1000

# P99 latency
histogram_quantile(0.99,
  rate(nv_inference_request_duration_us_bucket[1m])) / 1000
```

### Batch Size Metrics

```promql
# Average batch size
rate(nv_inference_exec_count[1m])
  / rate(nv_inference_request_success[1m])
```

### GPU Metrics

```promql
# GPU utilization percentage (0-1, multiply by 100 for %)
nv_gpu_utilization * 100

# GPU memory used
nv_gpu_memory_used_bytes

# GPU memory percentage
(nv_gpu_memory_used_bytes / nv_gpu_memory_total_bytes) * 100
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
# Pending requests
nv_inference_pending_request_count

# Average queue time (µs)
rate(nv_inference_queue_duration_us[1m])
  / rate(nv_inference_request_success[1m])
```

## Model Comparison Queries

### Compare throughput across models

```promql
# Show all model throughputs
rate(nv_inference_request_success[1m])
```

### Find highest-throughput model

```promql
# Most inferences per second
topk(3,
  rate(nv_inference_request_success[5m]))
```

### Find lowest-latency model

```promql
# Lowest latency wins
topk(1,
  rate(nv_inference_compute_infer_duration_us[5m])
  / rate(nv_inference_request_success[5m]))
```

### Compare efficiency (throughput per GPU %)

```promql
# Requests per second per GPU utilization point
rate(nv_inference_request_success[5m])
  / (nv_gpu_utilization / 100)
```

## Troubleshooting

### Prometheus not scraping

```bash
# Check Prometheus targets
curl http://localhost:4604/api/v1/targets

# Verify Triton metrics endpoint
curl http://localhost:4602/metrics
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

# Check if Triton is exposing metrics
curl http://localhost:4602/metrics | grep nv_inference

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
│   └── triton-alerts.yml                 # Prometheus alert rules
└── dashboards/                           # Six dashboards, auto-loaded (list below)
```

## Available Metrics

### Triton Inference Metrics

Exposed by Triton on port 8002 (mapped to 4602):

| Metric | Description |
|--------|-------------|
| `nv_inference_request_success` | Total successful requests |
| `nv_inference_request_failure` | Total failed requests |
| `nv_inference_count` | Number of inferences performed |
| `nv_inference_exec_count` | Number of model executions |
| `nv_inference_request_duration_us` | End-to-end request duration |
| `nv_inference_queue_duration_us` | Time in queue |
| `nv_inference_compute_input_duration_us` | Input processing time |
| `nv_inference_compute_infer_duration_us` | Inference computation time |
| `nv_inference_compute_output_duration_us` | Output processing time |
| `nv_inference_pending_request_count` | Current queue depth |
| `nv_gpu_utilization` | GPU usage (0-1 decimal, multiply by 100 for %) |
| `nv_gpu_memory_total_bytes` | Total GPU memory |
| `nv_gpu_memory_used_bytes` | Used GPU memory |
| `nv_gpu_power_usage` | GPU power consumption (watts) |
| `nv_gpu_power_limit` | GPU power limit (watts) |
| `nv_energy_consumption` | Total energy consumed |

**View all Triton metrics:** `curl http://localhost:4602/metrics`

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
`triton-unified-dashboard.json`, `gpu-metrics-dashboard.json`, `logs.json`.
All carry the `openprocessor` tag and a links dropdown. Metric names are
pinned by `tests/test_monitoring_metrics.py`. See
`docs-site/docs/operations/monitoring.mdx` for what each panel uses.
