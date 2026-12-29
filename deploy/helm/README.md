# OpenProcessor Helm chart (scale-out)

`deploy/helm/openprocessor` runs the stack on Kubernetes: the API (the Rust front and the Python API), one Deployment per Celery queue group scaled on queue length by [KEDA](https://keda.sh/), the frame engine in its own GPU pod, Postgres (our vchord image) and Valkey, and Cropwright behind an ingress. The user page is `docs-site/docs/deployment/kubernetes.mdx`.

Status: the chart is **validated by rendering** (`scripts/deploy/validate_helm_chart.sh`: `helm lint --strict`, `helm template`, kubeconform) and by `tests/deploy/`. It has not run on a cluster. The cluster run (a `kind` cluster with KEDA, Valkey and the fake engine of `docker/test/`) is a wave step of the deployment plan, and the items under "Not proven yet" wait for it.

## Install

```bash
helm install op deploy/helm/openprocessor --namespace openprocessor --create-namespace \
  --set persistence.models.existingClaim=op-models \
  --set ingress.enabled=true --set ingress.host=photos.example.com --set ingress.tlsSecretName=photos-tls
```

Needs, before install:

- **KEDA** (v2.19 or newer) for the scalers; `--set keda.enabled=false` runs every worker at its minimum instead.
- **NVIDIA device plugin** (or the GPU Operator) so `nvidia.com/gpu` is advertised; `gpu.resource` names the resource.
- A **ReadWriteMany** storage class for `state`, `store` and `models` (EFS, Filestore, Azure Files, CephFS, NFS), or `--set persistence.<name>.existingClaim=...`.
- Only with `segmenter.enabled`: the three **SAM 3 files** (`model.safetensors`, `vocab.json`, `merges.txt` of [facebook/sam3](https://huggingface.co/facebook/sam3), gated) in the `segmenter` volume. You fetch them yourself, after you accept the [SAM License](https://huggingface.co/facebook/sam3/blob/3c879f39826c281e95690f02c7821c4de09afae7/LICENSE); it also covers what the apps that call your engine do with it. The pinned revision and hashes are in `scripts/lib/segmenter_weights.sh`.
- The **TensorRT engines** in the `models` volume. Engines are built for one GPU type and TensorRT version; build them on a node of the same GPU family (`./openprocessor models install`, or the export image) and copy `models/` into the volume. The chart does not build engines.

## Layout

| Object | What it is | Scaling |
|---|---|---|
| `front` | Rust API front, 8000 (public) and 8001 (internal) | fixed `front.replicas` |
| `api-py` | Python API, one uvicorn process per pod | HPA on CPU; `OP_API_REPLICAS` is the HPA `maxReplicas`, so the database pool shares never exceed the totals |
| `frame-engine` | the frame engine (every model in process), `nvidia.com/gpu: 1`, the model repository read-only, `Recreate` | `frameEngine.replicas`, one pod per GPU node |
| `segmenter` | optional (`segmenter.enabled`): SAM 3, `nvidia.com/gpu: 1`, its weights read-only, `Recreate`; its own network policy lets in the frame engine (gRPC), and `api-py` and the `jobs` and `open-vocab` workers (HTTP), nothing else, since its ports have no sign-in | one pod |
| `worker-<kind>` | one per entry of `workers` (queue, concurrency, grace) | KEDA `ScaledObject` on the queue's Valkey list |
| `worker-periodic`, `beat` | singletons | never scaled |
| `db-migrate` | Job, Helm hook `post-install,pre-upgrade` | |
| `postgres`, `valkey` | StatefulSets, or external (`postgresql.mode`, `valkey.mode`) | |
| `cropwright` | the web frontend, the only thing an ingress routes to | fixed |

Scale-down rules (the plan's lane 15): the Redis list length counts only waiting messages, so a running task is invisible to the scaler. Every worker therefore gets `terminationGracePeriodSeconds` at least the compose `stop_grace_period` of its kind and `REMAP_SIGTERM=SIGQUIT` (running tasks finish), a `cooldownPeriod`, a slow HPA scale-down (one pod per `keda.scaleDown.periodSeconds` after a stabilisation window), and `minReplicas: 1` for the kinds whose tasks outlive any sensible grace (`jobs`, `library`, `library_scan`). A task longer than the broker's visibility timeout (`VISIBILITY_TIMEOUT_S`, 6 h) is redelivered.

## Postgres

`postgresql.mode: internal` runs `openprocessor-postgres` (PostgreSQL 18, pgvector, VectorChord) as a StatefulSet. `external` points at a database you run: it needs `shared_preload_libraries=vchord` and a superuser for `CREATE EXTENSION`; migrations run as that superuser. No managed service is offered (RDS does not list `vchord`). CloudNativePG running our image is the documented route; whether the image meets CloudNativePG's container-image requirements is **not confirmed** (the wave reads that page and runs it). Until then use the StatefulSet.

## Secrets

By default the chart makes the passwords once and keeps them across upgrades (`lookup`; the Secret carries `helm.sh/resource-policy: keep`). For GitOps (`helm template`, Argo CD) create the Secret yourself and set `secrets.existingSecret`: keys `super_password`, `owner_password`, `app_password`, `vector_password`, `valkey_password`, `valkey.conf` (`requirepass <valkey_password>`) and `library_token_key` (a Fernet key). KEDA reads the Valkey password from that Secret through a `TriggerAuthentication` (`secretTargetRef`), as the [Redis Lists scaler docs](https://keda.sh/docs/2.21/scalers/redis-lists/) show.

Who may call the frame engine is a second Secret, `<full name>-engine-clients`, which the chart makes and keeps the same way, **also when `secrets.existingSecret` is set**. For GitOps create it as well and name it in `secrets.engineClientsSecret`, with two keys. `openprocessor` is the product's secret, at least 32 bytes. `clients.toml` names each client:

```toml
[[client]]
name = "openprocessor"
secret_file = "/run/secrets/op_engine/openprocessor"
max_class = "live"
max_in_flight = 512
mounts = ["landing", "source", "projects"]
operator = true
```

The engine mounts every key of that Secret at `/run/secrets/op_engine`; each Python pod gets the `openprocessor` key only.

## Not proven yet

- Scale-up on queue length, scale-down after drain and no kill of a running long task (the `kind` wave run).
- KEDA's Redis scaler against Valkey 9 (the protocol is the same; the pair is unconfirmed until that run).
- Which code paths need a GPU in the API pods (`apiPy.gpu` is 0; compose reserves one).
- Not templated: the `backup` queue (needs the restic repository secrets and a target), `gpu_export` and `gpu_train` (the export image and the trainer), the VLM and video engine, the service-key files, SMTP and the monitoring stack.

## Checks

`scripts/deploy/validate_helm_chart.sh` (pre-commit and pre-push hook `helm-chart`; needs `helm` and `kubeconform`, a missing tool fails) and `pytest tests/deploy`.
