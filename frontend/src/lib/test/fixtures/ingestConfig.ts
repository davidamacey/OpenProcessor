import type {
  DetectFilter,
  EmbeddingPolicy,
  IngestConfigResponse,
  IngestPolicy,
} from '$contracts/ts/curationWire';

/** A served ingest policy (every key present), with per-test overrides of each block. */
export function servedIngestPolicy(
  over: {
    detect?: Partial<DetectFilter>;
    embedding?: Partial<EmbeddingPolicy>;
    revision?: number;
  } = {},
): IngestPolicy {
  return {
    detect: {
      min_confidence: null,
      min_box_area_frac: null,
      max_per_image: null,
      classes: null,
      exclude_classes: [],
      class_resolution: 'by_name',
      ...over.detect,
    },
    embedding: {
      min_confidence: null,
      min_box_area_frac: null,
      max_per_image: null,
      mode: 'all',
      classes: [],
      ...over.embedding,
    },
    clustering: { automatic: true },
    revision: over.revision ?? 1,
  };
}

/** A served `GET {API_PREFIX}/ingest/config` body, with per-test overrides. */
export function servedIngestConfig(
  overrides: Partial<IngestConfigResponse> = {},
): IngestConfigResponse {
  return {
    upload: {
      enabled: true,
      max_images_per_request: 128,
      max_bytes_per_request: 500 * 1024 * 1024,
      accepted_extensions: ['.jpg', '.jpeg', '.png'],
      persists_bytes: true,
      direct: false,
    },
    batch: { enabled: true, max_items: 256, source_roots: [] },
    region_drain: { poll_interval_s: 10, stable_polls: 3 },
    detector: null,
    policy: servedIngestPolicy(),
    ...overrides,
  };
}
