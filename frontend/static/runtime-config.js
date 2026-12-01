// __INGEST_MAX_REQUEST_MB__ is substituted at container start (docker-entrypoint.sh) from
// OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB, the deployment-owned nginx client_max_body_size cap that
// ingestConfig.ts's upload chunk planner needs to know. The unresolved literal (local dev, or a
// skipped entrypoint) is recognized there as "unset", as normalizeApiPrefix treats __API_PREFIX__.
window.__CROPWRIGHT_INGEST_MAX_REQUEST_MB__ = '__INGEST_MAX_REQUEST_MB__';
// The dataset-archive upload cap (OP_CROPWRIGHT_DATASET_UPLOAD_MAX_MB); the unresolved literal
// means "unset" (src/lib/datasets/uploadCap.ts).
window.__CROPWRIGHT_DATASET_UPLOAD_MAX_MB__ = '__DATASET_UPLOAD_MAX_MB__';
