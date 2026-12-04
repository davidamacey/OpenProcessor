/**
 * The cached 2-d embedding projection (`/viz/projection*`).
 */
import { apiFetch, isPlainObject, qs, scoped } from '$lib/api';
import type { LatestJobStatus } from '$lib/jobs/jobPhase';
import type { ItemFilterQuery } from '$lib/types_itemFilter';
import { ApiError, structuredDetail } from '$lib/api_errors';

// -- embedding projection (2-d visualization overlay, Phase 5) -----------
//
// curation strategy plan §2.7/§5.6/§7 — `embedding_viz.py`
// + `viz.py` (OpenProcessor). UMAP-as-a-visualization-only overlay is the
// one method in the whole curation-strategy plan that was NOT validated
// in Phase 2 before implementation started; its own §6 acceptance bar
// (2-d neighborhood purity vs. the real IVF cluster_id) decides whether
// it ships plain, ships behind an "approximate" banner, or doesn't ship
// at all. Nothing here assumes an outcome — `isEmbeddingVizAvailable`
// (strategies.ts) is what actually gates whether any UI renders at all,
// exactly like `isDiverseOverlayAvailable` gates Phase 4's `diverse`
// overlay.
//
// Coordinates are cached/batch-computed server-side (plan §2.7's
// non-negotiable rule: "never fit on a request path") — `getVizProjection`
// only ever serves whatever the last `rebuildVizProjection()` job
// produced.

/**
 * One projected point. `colour_index` is the served legend slot of its class (the plot maps a
 * slot to a palette colour, never a class); `matched` is false when the shared filter leaves
 * the point out, so it is drawn dimmed.
 */
export interface VizPoint {
  crop_id: string;
  x: number;
  y: number;
  cluster_uid: string | null;
  class_name: string | null;
  class_source: string | null;
  matched: boolean;
  colour_index: number;
  /** The item's served thumbnail, with its `c` cache key; the picture is this URL plus a `size`. */
  thumbnail_url: string;
}

/** One class of the scatter: `class_name` is null for the points with no class. */
export interface VizLegendEntry {
  class_name: string | null;
  colour_index: number;
  count: number;
}

export interface VizProjectionResponse {
  points: VizPoint[];
  legend: VizLegendEntry[];
  /** `points.length`, kept as a field for parity with other list responses
   *  in this file — the server doesn't send a separate total, there's no
   *  pagination here (`max_points` is a hard cap, not a page size). */
  total: number;
  /** Not on the wire: `false` only for the served 404 `projection_not_built`. */
  built: boolean;
  fitted_at: string | null;
  projection_version: string | null;
  /** True iff some in-scope crop's cached coordinates predate the latest
   *  fit (partial-coverage signal, same philosophy as the scores
   *  endpoints' `field_coverage`) — `false` when `built` is `false`. */
  stale: boolean;
}

const EMPTY_VIZ_PROJECTION: VizProjectionResponse = {
  points: [],
  legend: [],
  total: 0,
  built: false,
  fitted_at: null,
  projection_version: null,
  stale: false,
};

function parseVizPoint(raw: unknown): VizPoint | null {
  if (!isPlainObject(raw)) return null;
  const { crop_id, x, y } = raw;
  const { thumbnail_url } = raw;
  if (typeof crop_id !== 'string' || !crop_id) return null;
  if (typeof thumbnail_url !== 'string' || !thumbnail_url) return null;
  if (typeof x !== 'number' || !Number.isFinite(x)) return null;
  if (typeof y !== 'number' || !Number.isFinite(y)) return null;
  const cluster_uid = typeof raw.cluster_uid === 'string' ? raw.cluster_uid : null;
  return {
    crop_id,
    x,
    y,
    cluster_uid,
    class_name: typeof raw.class_name === 'string' ? raw.class_name : null,
    class_source: typeof raw.class_source === 'string' ? raw.class_source : null,
    matched: raw.matched !== false,
    thumbnail_url,
    colour_index:
      typeof raw.colour_index === 'number' && Number.isInteger(raw.colour_index)
        ? raw.colour_index
        : 0,
  };
}

function parseLegendEntry(raw: unknown): VizLegendEntry | null {
  if (!isPlainObject(raw)) return null;
  const { colour_index, count } = raw;
  if (typeof colour_index !== 'number' || typeof count !== 'number') return null;
  return {
    class_name: typeof raw.class_name === 'string' ? raw.class_name : null,
    colour_index,
    count,
  };
}

/**
 * Fetch the cached 2-d projection (`ProjectionResponse`). Only the served
 * 404 `projection_not_built` means "nothing fit yet" (`built: false`); every
 * other failure, including a 404 without that code, a 503
 * `projection_unavailable` and a network error, rejects so the caller shows
 * the served message (`apiErrorText`) instead of a false "not built yet".
 */
export async function getVizProjection(
  query: ItemFilterQuery,
  maxPoints?: number,
  signal?: AbortSignal,
): Promise<VizProjectionResponse> {
  let raw: unknown;
  try {
    raw = await apiFetch<unknown>(
      `${scoped()}/viz/projection${qs({ ...query, max_points: maxPoints })}`,
      {},
      signal,
    );
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) {
      const d = structuredDetail<{ error: string; message: string }>(e);
      if (d?.error === 'projection_not_built') return EMPTY_VIZ_PROJECTION;
    }
    throw e;
  }
  if (!isPlainObject(raw)) throw new Error('The projection response was not an object.');
  const rawPoints = Array.isArray(raw.points) ? raw.points : [];
  const points = rawPoints.map(parseVizPoint).filter((p): p is VizPoint => p != null);
  const rawLegend = Array.isArray(raw.legend) ? raw.legend : [];
  return {
    points,
    legend: rawLegend.map(parseLegendEntry).filter((e): e is VizLegendEntry => e != null),
    total: points.length,
    built: true,
    fitted_at: typeof raw.fitted_at === 'string' ? raw.fitted_at : null,
    projection_version:
      typeof raw.projection_version === 'string' ? raw.projection_version : null,
    stale: raw.stale === true,
  };
}

/**
 * Background rebuild-job snapshot. CONFIRMED (2026-09-10) against the
 * real `embedding_viz._JobState` — flat, not the nested
 * `{running, result: {...}}` shape this file originally guessed:
 * `status` is a string enum (`'idle' | 'running' | 'completed' |
 * 'failed' | 'cancelled'`), timestamps are unix-epoch numbers (`0` when
 * unset, not `null`), and `n_written`/`projection_version` are top-level
 * fields, not nested under a `result` key.
 */
export interface VizProjectionJob {
  job_id: string;
  status: LatestJobStatus;
  scope: string;
  cluster_uid: string | null;
  n_pool: number;
  n_written: number;
  started_at: number;
  finished_at: number;
  error: string | null;
  projection_version: string | null;
}

/**
 * Kick off a projection (re)fit — a background job, not a request-path
 * fit (plan §2.7/§3: "coordinates cached/batch-computed... never fit on
 * a request path"). Unlike `getVizProjection`, this is an explicit
 * user-initiated action (the operator clicked "Rebuild"), so — matching
 * the `buildRegionFpCentroids`/`clusterRegions` precedent — it lets the
 * error propagate for the caller to catch + toast rather than swallowing
 * it into a fallback value.
 */
export function rebuildVizProjection(signal?: AbortSignal): Promise<VizProjectionJob> {
  return apiFetch<VizProjectionJob>(
    `${scoped()}/viz/projection/rebuild`,
    { method: 'POST' },
    signal,
  );
}

/** Current rebuild-job snapshot — poll this after `rebuildVizProjection()`. */
export function getVizProjectionStatus(signal?: AbortSignal): Promise<VizProjectionJob> {
  return apiFetch<VizProjectionJob>(`${scoped()}/viz/projection/status`, {}, signal);
}

/** Cancel a running rebuild. `cancelled` is false when nothing was running. */
export function cancelVizProjection(
  signal?: AbortSignal,
): Promise<VizProjectionJob & { cancelled: boolean }> {
  return apiFetch<VizProjectionJob & { cancelled: boolean }>(
    `${scoped()}/viz/projection/cancel`,
    { method: 'POST' },
    signal,
  );
}
