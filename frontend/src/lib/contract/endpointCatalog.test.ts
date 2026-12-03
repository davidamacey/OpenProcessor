/**
 * Endpoint catalog: every backend call the frontend makes (path template
 * + method + query params), checked against the vendored OpenAPI
 * snapshot (`contracts/openapi/curation.json`, synced
 * from OpenProcessor's `contracts/openapi/curation.json` via `npm run
 * contract:sync`). A path/method that disappears or renames on the
 * backend, or a query param the backend stops declaring, fails here.
 *
 * The call sites are extracted mechanically by
 * `apiCallScanner.ts::scanApiCallSites` — every `${scoped()}/...`
 * template in the scanned files — not hand-copied. `scoped()` is the
 * one function every scoped call builds its URL through (`api.ts`,
 * groundwork for multi-project support); `globalApi()` is a separate,
 * currently-unused builder for endpoints that will stay global once
 * projects land — no call site uses it yet, so there is nothing for
 * this catalog to scan there. New files are added
 * to `SCANNED_FILES` deliberately; the "no other file references
 * scoped()" guard below fails the build if a future call site lands
 * somewhere this test doesn't look, so that omission can't happen
 * silently.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import { describe, expect, it } from 'vitest';
import openapi from '$contracts/openapi/curation.json';
import frontRoutes from '$contracts/json/front_routes.json';
import { scanApiCallSites, type ApiCallSite } from './apiCallScanner';

const here = path.dirname(fileURLToPath(import.meta.url));
const srcRoot = path.resolve(here, '..', '..');

/** Every file that composes a backend URL through `${scoped()}`. */
const SCANNED_FILES = [
  'lib/api_assist.ts',
  'lib/api_assistLoop.ts',
  'lib/api_autoLabel.ts',
  'lib/api_bakeoff.ts',
  'lib/api_classes.ts',
  'lib/api_clusters.ts',
  'lib/api_cropRead.ts',
  'lib/api_cropWrites.ts',
  'lib/api_datasetImport.ts',
  'lib/api_export.ts',
  'lib/api_images.ts',
  'lib/api_libraryTidy.ts',
  'lib/api_ingest.ts',
  'lib/api_models.ts',
  'lib/api_packs.ts',
  'lib/api_profiles.ts',
  'lib/api_regionBoxes.ts',
  'lib/api_regions.ts',
  'lib/api_reprocess.ts',
  'lib/api_review.ts',
  'lib/api_scores.ts',
  'lib/api_select.ts',
  'lib/api_settings.ts',
  'lib/api_stats.ts',
  'lib/api_table.ts',
  'lib/api_train.ts',
  'lib/api_viz.ts',
  'lib/sse.ts',
  'lib/components/SlotCard.svelte',
  'lib/api_vlm.ts',
  'lib/api_configTest.ts',
  'lib/api_openVocab.ts',
  'lib/api_regionStage.ts',
  'lib/api_detector.ts',
  'lib/api_labelConfirmation.ts',
  'lib/api_labelOps.ts',
  'lib/api_quality.ts',
  'lib/api_map.ts',
  'lib/api_bulkIngest.ts',
  'lib/api_ingestSources.ts',
  'lib/api_embeddingSpaces.ts',
  'lib/api_jobs.ts',
  'lib/api_nearDup.ts',
  'lib/api_workflow.ts',
  'lib/api_presets.ts',
  'lib/api_library.ts',
  'lib/api_libraryMetadata.ts',
  'lib/api_librarySend.ts',
  'lib/api_libraryPeople.ts',
  'lib/api_libraryCollections.ts',
  'lib/api_libraryReport.ts',
  'lib/api_libraryPlaces.ts',
  'lib/api_libraryPoints.ts',
  'lib/api_libraryVideo.ts',
  'lib/api_identityText.ts',
  'lib/api_libraryExclusions.ts',
  'lib/api_libraryThings.ts',
  'lib/api_librarySettings.ts',
  'lib/api_libraryEncoder.ts',
  'lib/api_libraryCalendar.ts',
  'lib/api_libraryMemories.ts',
  'lib/api_libraryPrints.ts',
  'lib/api_libraryStacks.ts',
  'lib/api_libraryRanking.ts',
  'lib/api_libraryToday.ts',
  'lib/api_libraryRunning.ts',
  'lib/api_libraryTidy.ts',
  'lib/api_libraryViewer.ts',
  'lib/api_libraryLookup.ts',
  'lib/api_sharing.ts',
  'lib/api_libraryLocked.ts',
  'lib/api_libraryPhones.ts',
  'lib/api_libraryBrowse.ts',
  'lib/library/viewBeacon.ts',
] as const;

/** The HTTP core (`apiFetch`, `scoped()`): composes no backend URL itself. */
const HTTP_CORE_FILE = 'lib/api.ts';

/** Every file that composes a backend URL through `${globalApi()}` — the
 *  small set of routes P1 keeps global (never project-scoped): the
 *  project list itself, and the global health/events used before a
 *  project is even selected. */
const GLOBAL_SCANNED_FILES = [
  'lib/api_projects.ts',
  'lib/api_stats.ts',
  'lib/sse.ts',
  'lib/api_vlm.ts',
  'lib/api_combine.ts',
  'lib/api_jobs.ts',
  'lib/api_presets.ts',
  'lib/api_embeddingSpaces.ts',
  'lib/api_backup.ts',
  'lib/api_sharing.ts',
  'lib/api_sharingRecipient.ts',
  'lib/api_libraryPhones.ts',
] as const;

/** Every file that composes a backend URL through
 *  `${projectPrefix(project)}` — a SCOPED route addressed through a
 *  specific project's own served prefix rather than the active one
 *  (`/projects` row actions such as pause/resume). Resolved against the
 *  scoped OpenAPI paths exactly like `${scoped()}`. */
const PROJECT_PREFIX_MARKER = '${projectPrefix(project)}';
const PROJECT_PREFIX_SCANNED_FILES = [
  'lib/api_projects.ts',
  'lib/api_combine.ts',
  'lib/api_libraryCalendar.ts',
  'lib/api_sharingRecipient.ts',
] as const;

function read(rel: string): string {
  return readFileSync(path.join(srcRoot, rel), 'utf-8');
}

/** The query keys of the library filter, as `LibraryFilter` (generated `libraryWire.ts`) sends
 *  them: the four library reads below spread it with `qs({ ...query })`, which the scanner cannot
 *  expand, so their overrides list the keys. A test pins this list to the generated type. */
const LIBRARY_FILTER_KEYS = [
  'taken_from',
  'taken_to',
  'on_this_day',
  'class_name',
  'place',
  'geo_bbox',
  'camera_model',
  'lens_model',
  'keyword',
  'favourite',
  'pick',
  'album',
  'not_in_album',
  'has_location',
  'text',
  'smart_album',
  'person',
  'person_any',
  'visibility',
  'collapse_stacks',
  'quality',
  'event',
  'trip',
  'folder',
  'rule',
  'size_min_bytes',
  'size_max_bytes',
  'colour',
  'media_kind',
];

/** The query keys `getPlayback` sends: the generated `PlaybackQuery`, repeated keys (`supported`,
 *  `failed`). A test pins this list to the generated type. */
const PLAYBACK_KEYS = ['supported', 'failed'];

/** The query keys `getSearch` sends: the library filter and the search terms; the generated
 *  `SearchQuery` also holds `example_image_id`, which the screens do not send. A test pins this
 *  list to the generated type. */
const LIBRARY_SEARCH_KEYS = [...LIBRARY_FILTER_KEYS, 'q', 'cursor', 'limit'];

/**
 * A handful of call sites compose the path from a runtime object
 * property (a slot's own declared `endpoints`/`extras.datasetExport`
 * paths — `spec.buildPath`, `spec.statusPath`, `spec.endpoints.patchMeta`/
 * `batchStatus`) rather than a literal or a module-level
 * constant, which `apiCallScanner` can't resolve statically.
 *
 * Each override is anchored to a `marker` — a unique, nearby string
 * (the enclosing function's declaration) that must appear verbatim in
 * the scanned file — and resolves to the nearest scanned call site
 * *after* that marker. `patchSlotMeta`/`batchRegionStatus`
 * both happen to share the identical raw template text
 * (`` `${scoped()}${path}` ``), so matching by raw text alone would
 * be ambiguous; matching by (marker, nearest-following-site) is not.
 *
 * `path`/`method`/`queryParams` are optional: an omitted field keeps
 * whatever the scanner itself resolved (e.g. `getRegions`'s query keys
 * ARE mechanically resolved via its `RegionsQuery` interface — only its
 * `browsePath` parameter, a runtime string, needs a path override).
 */
const MANUAL_OVERRIDES: Array<{
  file:
    | (typeof SCANNED_FILES)[number]
    | (typeof GLOBAL_SCANNED_FILES)[number]
    | (typeof PROJECT_PREFIX_SCANNED_FILES)[number];
  marker: string;
  /** Which call-site marker the override anchors to; default `'scoped'`. */
  scan?: 'scoped' | 'projectPrefix';
  path?: string;
  method?: string;
  queryParams?: string[] | null;
}> = [
  {
    file: 'lib/api_export.ts',
    marker: 'export function exportSingleClass(',
    // spec.buildPath: a region slot's declared extras.datasetExport.buildPath,
    // '/export/single_class' for the built-in profile today.
    path: '/export/single_class',
    method: 'POST',
    queryParams: [],
  },
  {
    file: 'lib/api_export.ts',
    marker: 'export function exportSingleClassStatus(',
    path: '/export/single_class/status',
    method: 'GET',
    queryParams: ['profile_name'],
  },
  {
    file: 'lib/api_cropWrites.ts',
    marker: 'export async function patchSlotMeta(',
    // spec.endpoints.patchMeta — '/crops/{id}/region_meta' today.
    path: '/crops/*/region_meta',
    method: 'PATCH',
    queryParams: [],
  },
  {
    file: 'lib/api_regionBoxes.ts',
    marker: 'export async function batchRegionStatus(',
    // spec.endpoints.batchStatus — '/regions/batch_status' today.
    path: '/regions/batch_status',
    method: 'POST',
    queryParams: [],
  },
  {
    file: 'lib/api_regions.ts',
    marker: 'export async function getRegions(',
    // browsePath is the slot's declared capabilities.queue.browsePath —
    // '/regions' for a region slot. Query params ARE
    // resolved mechanically (RegionsQuery), so only path is overridden.
    path: '/regions',
  },
  {
    file: 'lib/api_reprocess.ts',
    marker: 'export function runServedNextStep(',
    // step.method/step.path: a finished import's served `next_steps`
    // entry: `POST /clusters/runs` (cluster_regions) or
    // `POST /cluster/umap/rebuild` (recluster); anything else it serves is
    // the server's own route.
    path: '/clusters/runs',
    method: 'POST',
    queryParams: [],
  },
  {
    file: 'lib/components/SlotCard.svelte',
    marker: 'const thumbUrl = $derived.by(',
    // thumbCap.path(id, boxId, size) — a region slot declares
    // '/crops/{id}/region_thumbnail?box_id={boxId}&size={size}'
    // (capabilities.subBox.thumbnail.path).
    path: '/crops/*/region_thumbnail',
    method: 'GET',
    queryParams: ['box_id', 'size'],
  },
  {
    file: 'lib/api_combine.ts',
    scan: 'projectPrefix',
    marker: 'export function runCombineNextStep(',
    // step.method/step.path: a finished combine job's served `next_steps`
    // entry, run against the target project's own prefix. The step the
    // backend serves is `POST /cluster/umap/rebuild` (recluster; OpenProcessor
    // f14f4ddc, project-relative, checked against the OpenAPI backend-side).
    // The frontend sends whatever path is served; this anchors the real route.
    path: '/cluster/umap/rebuild',
    method: 'POST',
    queryParams: [],
  },
  {
    file: 'lib/api_library.ts',
    marker: 'export function getTimelineBuckets(',
    queryParams: [...LIBRARY_FILTER_KEYS, 'granularity'],
  },
  {
    file: 'lib/api_sharingRecipient.ts',
    scan: 'projectPrefix',
    marker: 'export function getOwnMonths(',
    queryParams: [...LIBRARY_FILTER_KEYS, 'granularity'],
  },
  {
    file: 'lib/api_sharingRecipient.ts',
    scan: 'projectPrefix',
    marker: 'export function getOwnPhotos(',
    queryParams: [...LIBRARY_FILTER_KEYS, 'bucket', 'cursor', 'limit'],
  },
  {
    file: 'lib/api_library.ts',
    marker: 'export function getTimelinePhotos(',
    queryParams: [...LIBRARY_FILTER_KEYS, 'bucket', 'cursor', 'limit', 'order'],
  },
  {
    // The grid asks the month of a photo by its id; `date` is the other way to ask, unused.
    file: 'lib/api_library.ts',
    marker: 'export function getTimelineLocate(',
    queryParams: [...LIBRARY_FILTER_KEYS, 'image_id', 'granularity'],
  },
  {
    file: 'lib/api_libraryMetadata.ts',
    marker: 'export function getPhotoNeighbours(',
    queryParams: [...LIBRARY_FILTER_KEYS, 'context', 'order', 'q', 'example_image_id'],
  },
  {
    file: 'lib/api_libraryPlaces.ts',
    marker: 'export function getFacets(',
    queryParams: [...LIBRARY_FILTER_KEYS, 'fields', 'limit'],
  },
  {
    file: 'lib/api_libraryVideo.ts',
    marker: 'export function getPlayback(',
    queryParams: PLAYBACK_KEYS,
  },
  {
    file: 'lib/api_libraryPlaces.ts',
    marker: 'export function getSearch(',
    queryParams: LIBRARY_SEARCH_KEYS,
  },
  {
    // `qs({ ...query })` of a Pick of the generated PeopleQuery; the keys are its members.
    file: 'lib/api_libraryPeople.ts',
    marker: 'export function getPeople(',
    queryParams: ['cursor', 'limit', 'include_hidden', 'named', 'sort'],
  },
];

interface ResolvedCall {
  file: string;
  path: string;
  method: string;
  queryParams: string[] | null;
  raw: string;
}

function resolveCalls(file: string, marker: string = '${scoped()}'): ResolvedCall[] {
  const src = read(file);
  const sites: ApiCallSite[] = scanApiCallSites(src, marker);
  // An override applies only to the scan kind it names (default scoped);
  // none apply to the ${globalApi()} scan.
  const overridesForFile = MANUAL_OVERRIDES.filter(
    (o) =>
      o.file === file &&
      (o.scan === 'projectPrefix' ? PROJECT_PREFIX_MARKER : '${scoped()}') === marker,
  );

  // marker -> the index of the nearest scanned site after it.
  const overrideSiteIndex = new Map<number, (typeof overridesForFile)[number]>();
  for (const o of overridesForFile) {
    const markerIdx = src.indexOf(o.marker);
    expect(
      markerIdx,
      `manual override marker not found in ${file}: ${o.marker}`,
    ).toBeGreaterThan(-1);
    const candidates = sites
      .filter((s) => s.index > markerIdx)
      .sort((a, b) => a.index - b.index);
    expect(
      candidates.length,
      `manual override marker matched no following call site in ${file}: ${o.marker}`,
    ).toBeGreaterThan(0);
    overrideSiteIndex.set(candidates[0].index, o);
  }

  return sites.map((s) => {
    const override = overrideSiteIndex.get(s.index);
    return {
      file,
      path: override?.path ?? s.pathTemplate,
      method: override?.method ?? s.method,
      queryParams:
        override?.queryParams !== undefined ? override.queryParams : s.queryParams,
      raw: s.raw,
    };
  });
}

function grepFilesWith(marker: string): string[] {
  let out = '';
  try {
    out = execFileSync(
      'grep',
      ['-rlF', '--include=*.ts', '--include=*.svelte', marker, srcRoot],
      { encoding: 'utf-8' },
    );
  } catch (e) {
    if ((e as { status?: number }).status !== 1) throw e;
  }
  return out
    .split('\n')
    .filter(Boolean)
    .map((p) => path.relative(srcRoot, p))
    .filter(
      (p) => !p.endsWith('.test.ts') && !p.startsWith(path.join('lib', 'contract')),
    );
}

describe('endpoint catalog: completeness', () => {
  it('every per-track wrapper module exists and is in the scanner lists its track needs', () => {
    const expected: Record<
      string,
      { scoped: boolean; global: boolean; prefix: boolean }
    > = {
      'lib/api_vlm.ts': { scoped: true, global: true, prefix: false },
      'lib/api_combine.ts': { scoped: false, global: true, prefix: true },
      'lib/api_configTest.ts': { scoped: true, global: false, prefix: false },
      'lib/api_openVocab.ts': { scoped: true, global: false, prefix: false },
      'lib/api_regionStage.ts': { scoped: true, global: false, prefix: false },
      'lib/api_detector.ts': { scoped: true, global: false, prefix: false },
    };
    const sets = {
      scoped: new Set<string>(SCANNED_FILES),
      global: new Set<string>(GLOBAL_SCANNED_FILES),
      prefix: new Set<string>(PROJECT_PREFIX_SCANNED_FILES),
    };
    for (const f of TRACK_WRAPPER_FILES) {
      expect(() => read(f), `${f} does not exist`).not.toThrow();
      const want = expected[f];
      expect(sets.scoped.has(f), `${f} in SCANNED_FILES`).toBe(want.scoped);
      expect(sets.global.has(f), `${f} in GLOBAL_SCANNED_FILES`).toBe(want.global);
      expect(sets.prefix.has(f), `${f} in PROJECT_PREFIX_SCANNED_FILES`).toBe(
        want.prefix,
      );
    }
  });

  it('scans a non-trivial number of call sites (guards a vacuous pass)', () => {
    const total = SCANNED_FILES.reduce((n, f) => n + resolveCalls(f).length, 0);
    expect(total).toBeGreaterThan(50);
  });

  it('no other src/ file references ${scoped()} outside SCANNED_FILES', () => {
    // Mechanical completeness guard (§3.3's "endpoint catalog" design):
    // a new fetch call site in a file this test doesn't scan must fail
    // the build, not silently go unchecked.
    const out = execFileSync(
      'grep',
      ['-rl', '--include=*.ts', '--include=*.svelte', '${scoped()}', srcRoot],
      { encoding: 'utf-8' },
    );
    const hits = out
      .split('\n')
      .filter(Boolean)
      .map((p) => path.relative(srcRoot, p))
      .filter(
        (p) => !p.endsWith('.test.ts') && !p.startsWith(path.join('lib', 'contract')),
      );
    const scannedSet = new Set<string>(SCANNED_FILES);
    // The HTTP core declares `scoped()` and names it in its doc comments
    // only; it is exempt while it holds no call site of its own.
    const unscanned = hits.filter(
      (p) =>
        !scannedSet.has(p as (typeof SCANNED_FILES)[number]) &&
        !(p === HTTP_CORE_FILE && resolveCalls(p).length === 0),
    );
    expect(unscanned).toEqual([]);
  });

  it('no other src/ file references ${projectPrefix(project)} outside PROJECT_PREFIX_SCANNED_FILES', () => {
    const scannedSet = new Set<string>(PROJECT_PREFIX_SCANNED_FILES);
    expect(
      grepFilesWith(PROJECT_PREFIX_MARKER).filter((p) => !scannedSet.has(p)),
    ).toEqual([]);
  });

  for (const file of PROJECT_PREFIX_SCANNED_FILES) {
    it(`every projectPrefix() URL in ${file} uses the scanned marker`, () => {
      // A wrapper that names its parameter anything but `project` would
      // slip past the marker scan; fail instead of silently skipping it.
      const src = read(file);
      const uses = src.match(/\$\{projectPrefix\([^)]*\)\}/g) ?? [];
      expect(uses.length).toBeGreaterThan(0);
      expect(uses.filter((u) => u !== PROJECT_PREFIX_MARKER)).toEqual([]);
    });
  }

  it('no other src/ file references ${globalApi()} outside GLOBAL_SCANNED_FILES', () => {
    let out = '';
    try {
      out = execFileSync(
        'grep',
        ['-rl', '--include=*.ts', '--include=*.svelte', '${globalApi()}', srcRoot],
        { encoding: 'utf-8' },
      );
    } catch (e) {
      // grep exits 1 when there are no matches at all — not an error here.
      if ((e as { status?: number }).status !== 1) throw e;
    }
    const hits = out
      .split('\n')
      .filter(Boolean)
      .map((p) => path.relative(srcRoot, p))
      .filter(
        (p) => !p.endsWith('.test.ts') && !p.startsWith(path.join('lib', 'contract')),
      );
    const scannedSet = new Set<string>(GLOBAL_SCANNED_FILES);
    const unscanned = hits.filter(
      (p) => !scannedSet.has(p as (typeof GLOBAL_SCANNED_FILES)[number]),
    );
    expect(unscanned).toEqual([]);
  });
});

// -- OpenAPI lookup -----------------------------------------------------

interface OpenApiOpDoc {
  parameters?: Array<{ name?: string }>;
}
interface OpenApiDoc {
  paths: Record<string, Record<string, OpenApiOpDoc>>;
}
const doc = openapi as unknown as OpenApiDoc;

/** OpenAPI paths are absolute under the backend's own prefix
 *  (`/curation/...`, the default `OP_API_PREFIX`). P1 projects cutover:
 *  every SCOPED route additionally lives under `/projects/{project}`
 *  (`GLOBAL_ROUTES` below is the fixed, explicit list of what stays
 *  global) — `${scoped()}/foo` resolves against
 *  `/curation/projects/{project}/foo`, `${globalApi()}/foo` against
 *  `/curation/foo` directly. */
const OPENAPI_PREFIX = '/curation';
const SCOPED_OPENAPI_PREFIX = '/curation/projects/*';

function normalizeSegments(p: string): string[] {
  return p
    .split('/')
    .filter((s) => s.length > 0)
    .map((seg) =>
      seg.startsWith('{') && seg.endsWith('}') ? '*' : seg === '*' ? '*' : seg,
    );
}

interface OpenApiOperation {
  openApiPath: string;
  method: string;
  params: Set<string>;
}

function findOperation(
  frontendPath: string,
  method: string,
  scope: 'scoped' | 'global' = 'scoped',
): OpenApiOperation | null {
  const prefix = scope === 'scoped' ? SCOPED_OPENAPI_PREFIX : OPENAPI_PREFIX;
  const wanted = normalizeSegments(`${prefix}${frontendPath}`);
  // A frontend `*` (a runtime id) matches only an OpenAPI path PARAMETER,
  // never an OpenAPI literal segment; otherwise a literal sibling route
  // (`/projects/combine/{job_id}`) shadows `/projects/{project}/...` and
  // the first match carries the wrong parameter list. Among the remaining
  // candidates the one with the most exactly-equal literal segments wins.
  let best: { openApiPath: string; op: OpenApiOpDoc; literals: number } | null = null;
  for (const [openApiPath, methods] of Object.entries(doc.paths)) {
    if (!openApiPath.startsWith(OPENAPI_PREFIX)) continue;
    const opSegs = normalizeSegments(openApiPath);
    if (opSegs.length !== wanted.length) continue;
    const matches = opSegs.every((seg, i) => seg === '*' || seg === wanted[i]);
    if (!matches) continue;
    const op = methods[method.toLowerCase()];
    if (!op) continue;
    const literals = opSegs.filter((seg, i) => seg !== '*' && seg === wanted[i]).length;
    if (!best || literals > best.literals) best = { openApiPath, op, literals };
  }
  if (!best) return null;
  return {
    openApiPath: best.openApiPath,
    method,
    params: new Set(
      (best.op.parameters ?? []).map((p) => p.name).filter((x): x is string => !!x),
    ),
  };
}

/** Per-track wrapper modules (w9/w10 UI plan);
 *  each must exist and sit in the scanner lists its track needs. */
const TRACK_WRAPPER_FILES = new Set<string>([
  'lib/api_vlm.ts',
  'lib/api_combine.ts',
  'lib/api_configTest.ts',
  'lib/api_openVocab.ts',
  'lib/api_regionStage.ts',
  'lib/api_detector.ts',
]);

/** Calls whose query keys the scanner cannot resolve (an untyped
 *  passthrough such as a bare `Record<string, unknown>` filter object).
 *  Their path+method is still checked; their query keys are not, so each is
 *  named here and a test pins the list: a newly unresolved call, or a stale
 *  entry, fails instead of reporting a check that asserted nothing. */
const UNRESOLVED_QUERY = new Set<string>([
  'lib/api_clusters.ts GET /clusters',
  'lib/api_cropRead.ts GET /crops',
  'lib/api_images.ts GET /images',
  'lib/api_cropRead.ts GET /crops/locate',
  'lib/api_review.ts GET /review/*',
  'lib/api_review.ts GET /review/*/locate',
  'lib/api_review.ts GET /review/tabs',
  'lib/api_cropRead.ts GET /search/similar',
  'lib/api_cropRead.ts POST /search/image',
  'lib/api_cropRead.ts GET /search/text',
  'lib/api_stats.ts GET /stats/dataset',
  'lib/api_autoLabel.ts POST /pipeline/auto_label/start',
  'lib/api_detector.ts GET /detections/summary',
  'lib/api_images.ts GET /images/locate',
  'lib/api_map.ts GET /map/cells',
  'lib/api_table.ts GET /table',
  // A spread of the shared `ItemFilterQuery` (like /table and /stats/dataset above).
  'lib/api_viz.ts GET /viz/projection',
  // A spread of the library filter and the page limit (the events list).
  'lib/api_libraryCalendar.ts GET /library/events',
  // A spread of the match state, the cursor and the page limit (the calendar matches list).
  'lib/api_libraryCalendar.ts GET /library/calendar/matches',
  // A spread of the library filter and the page limit (the stacks and culling lists).
  'lib/api_libraryStacks.ts GET /library/stacks',
  'lib/api_libraryStacks.ts GET /library/culling/suggestions',
]);
const unresolvedSeen = new Set<string>();

/** Routes the Rust front serves itself: they are not in the Python OpenAPI snapshot. The list is
 *  `contracts/json/front_routes.json`, generated from the front's sources and read by
 *  `scripts/docs/check_docs_vs_code.py` too. `METHOD path` as the scanner resolves a scoped call. */
const SCOPE_PREFIX = '/curation/projects/{project}';
const FRONT_ROUTES = new Set<string>(
  frontRoutes.routes
    .filter((route) => route.path.startsWith(`${SCOPE_PREFIX}/`))
    .map((route) => `${route.method} ${route.path.slice(SCOPE_PREFIX.length)}`),
);

/** Routes the frontend already calls whose backend lane has not merged yet, like the backend's
 *  PENDING filter families. A call is excused only when its `METHOD path` (as the scanner resolves
 *  it) is listed. A listed route that now exists in the OpenAPI snapshot fails: the backend lane
 *  deletes its own lines. A listed route no file calls fails too, so the list cannot rot. */
const PENDING_ROUTES: Array<{
  route: string;
  lane: string;
  chapter: number;
  scope?: 'global';
}> = [
  { route: 'POST /library/search/ask', lane: 'L-Q2', chapter: 10 },
  { route: 'GET /library/search/ask/*', lane: 'L-Q2', chapter: 10 },
  { route: 'GET /library/videos/*/moments', lane: 'L-VSR', chapter: 14 },
  { route: 'GET /library/videos/*/people', lane: 'L-VFT', chapter: 14 },
  { route: 'GET /library/shares/choices', lane: 'L-AL', chapter: 15 },
  { route: 'GET /library/albums/*/share', lane: 'L-AL', chapter: 15 },
  { route: 'PUT /library/albums/*/share', lane: 'L-AL', chapter: 15 },
  { route: 'POST /library/albums/*/share/grants', lane: 'L-AL', chapter: 15 },
  { route: 'PATCH /library/albums/*/share/grants/*', lane: 'L-AL', chapter: 15 },
  { route: 'DELETE /library/albums/*/share/grants/*', lane: 'L-AL', chapter: 15 },
  { route: 'DELETE /library/albums/*/share', lane: 'L-AL', chapter: 15 },
  { route: 'POST /library/shares/links', lane: 'L-SL', chapter: 15 },
  { route: 'GET /library/shares/links', lane: 'L-SL', chapter: 15 },
  { route: 'PATCH /library/shares/links/*', lane: 'L-SL', chapter: 15 },
  { route: 'POST /library/shares/links/*/rotate', lane: 'L-SL', chapter: 15 },
  { route: 'DELETE /library/shares/links/*', lane: 'L-SL', chapter: 15 },
  { route: 'GET /library/shares/links/*/uploads', lane: 'L-GU', chapter: 15 },
  { route: 'DELETE /library/shares/links/*/uploads', lane: 'L-GU', chapter: 15 },
  { route: 'GET /library/partners', lane: 'L-PA', chapter: 15 },
  { route: 'POST /library/partners', lane: 'L-PA', chapter: 15 },
  { route: 'PATCH /library/partners/*', lane: 'L-PA', chapter: 15 },
  { route: 'DELETE /library/partners/*', lane: 'L-PA', chapter: 15 },
  { route: 'GET /library/people/*/links', lane: 'L-SP', chapter: 15 },
  { route: 'POST /library/people/*/links/find', lane: 'L-SP', chapter: 15 },
  { route: 'POST /library/people/*/links/*/accept', lane: 'L-SP', chapter: 15 },
  { route: 'POST /library/people/*/links/*/refuse', lane: 'L-SP', chapter: 15 },
  { route: 'DELETE /library/people/*/links/*', lane: 'L-SP', chapter: 15 },
  { route: 'PUT /library/people/*/share_optout', lane: 'L-SP', chapter: 15 },
  { route: 'GET /account/groups', lane: 'L-UG', chapter: 15, scope: 'global' },
  { route: 'POST /account/groups', lane: 'L-UG', chapter: 15, scope: 'global' },
  { route: 'PATCH /account/groups/*', lane: 'L-UG', chapter: 15, scope: 'global' },
  { route: 'DELETE /account/groups/*', lane: 'L-UG', chapter: 15, scope: 'global' },
  { route: 'PUT /account/groups/*/members', lane: 'L-UG', chapter: 15, scope: 'global' },
  { route: 'GET /account/people', lane: 'L-UG', chapter: 15, scope: 'global' },
  { route: 'GET /account/notifications', lane: 'L-EM', chapter: 15, scope: 'global' },
  { route: 'PUT /account/notifications', lane: 'L-EM', chapter: 15, scope: 'global' },
  {
    route: 'GET /notifications/unsubscribe/*',
    lane: 'L-EM',
    chapter: 15,
    scope: 'global',
  },
  { route: 'POST /account/devices/connect', lane: 'L-DC', chapter: 16, scope: 'global' },
  { route: 'GET /shared', lane: 'L-AL', chapter: 15, scope: 'global' },
  { route: 'GET /shared/partners', lane: 'L-PA', chapter: 15, scope: 'global' },
  { route: 'POST /shared/albums/*/upload', lane: 'L-GU', chapter: 15, scope: 'global' },
  { route: 'GET /shared/albums/*', lane: 'L-AL', chapter: 15, scope: 'global' },
  { route: 'GET /shared/albums/*/photos', lane: 'L-AL', chapter: 15, scope: 'global' },
  { route: 'GET /shared/albums/*/photos/*', lane: 'L-AL', chapter: 15, scope: 'global' },
  { route: 'PATCH /shared/albums/*', lane: 'L-AL', chapter: 15, scope: 'global' },
  { route: 'PUT /shared/albums/*/order', lane: 'L-AL', chapter: 15, scope: 'global' },
  { route: 'DELETE /shared/albums/*/photos', lane: 'L-AL', chapter: 15, scope: 'global' },
  { route: 'POST /shared/albums/*/copy', lane: 'L-CP', chapter: 15, scope: 'global' },
  {
    route: 'DELETE /shared/albums/*/membership',
    lane: 'L-AL',
    chapter: 15,
    scope: 'global',
  },
  { route: 'GET /shared/albums/*/activity', lane: 'L-AC', chapter: 15, scope: 'global' },
  { route: 'POST /shared/albums/*/activity', lane: 'L-AC', chapter: 15, scope: 'global' },
  {
    route: 'DELETE /shared/albums/*/activity/*',
    lane: 'L-AC',
    chapter: 15,
    scope: 'global',
  },
  { route: 'GET /shared/partners/*', lane: 'L-PA', chapter: 15, scope: 'global' },
  { route: 'GET /shared/partners/*/photos', lane: 'L-PA', chapter: 15, scope: 'global' },
  {
    route: 'GET /shared/partners/*/photos/*',
    lane: 'L-PA',
    chapter: 15,
    scope: 'global',
  },
  { route: 'POST /s/open', lane: 'L-SL', chapter: 15, scope: 'global' },
  { route: 'POST /s/*/password', lane: 'L-SL', chapter: 15, scope: 'global' },
  { route: 'PUT /s/*/me', lane: 'L-SL', chapter: 15, scope: 'global' },
  { route: 'GET /s/*', lane: 'L-SL', chapter: 15, scope: 'global' },
  { route: 'GET /s/*/photos', lane: 'L-SL', chapter: 15, scope: 'global' },
  { route: 'GET /s/*/photos/*', lane: 'L-SL', chapter: 15, scope: 'global' },
  { route: 'POST /s/*/zip', lane: 'L-SL', chapter: 15, scope: 'global' },
  { route: 'GET /s/*/zip/*', lane: 'L-SL', chapter: 15, scope: 'global' },
];
const pendingKey = (scope: 'scoped' | 'global', route: string): string =>
  `${scope}:${route}`;
const PENDING = new Map(
  PENDING_ROUTES.map((p) => [pendingKey(p.scope ?? 'scoped', p.route), p]),
);
const pendingSeen = new Set<string>();

function describeCalls(
  file: string,
  calls: ResolvedCall[],
  scope: 'scoped' | 'global',
): void {
  describe(file, () => {
    it('found at least one call site', () => {
      expect(calls.length).toBeGreaterThan(0);
    });

    for (const call of calls) {
      const label = `${call.method} ${call.path}`;
      if (scope === 'scoped' && FRONT_ROUTES.has(label)) {
        it(`${label} is served by the Rust front and is not in the OpenAPI contract`, () => {
          expect(
            findOperation(call.path, call.method, scope),
            `${label} is in FRONT_ROUTES but the OpenAPI contract still holds it`,
          ).toBeNull();
        });
        continue;
      }
      const pending = PENDING.get(pendingKey(scope, label));
      if (pending) {
        pendingSeen.add(pendingKey(scope, label));
        it(`${label} is pending its backend lane (${pending.lane}, chapter ${pending.chapter})`, () => {
          expect(
            findOperation(call.path, call.method, scope),
            `${label} now exists in the OpenAPI contract: remove it from the pending list`,
          ).toBeNull();
        });
        continue;
      }
      it(`${label} exists in the OpenAPI contract`, () => {
        const op = findOperation(call.path, call.method, scope);
        expect(
          op,
          `no OpenAPI operation matches ${label} (raw: ${call.raw})`,
        ).not.toBeNull();
      });

      if (call.queryParams == null) {
        unresolvedSeen.add(`${file} ${label}`);
      } else {
        const queryParams = call.queryParams;
        it(`${label} — every sent query key is a declared OpenAPI parameter`, () => {
          const op = findOperation(call.path, call.method, scope);
          if (!op) return; // already failed the existence assertion above
          const undeclared = queryParams.filter((k) => !op.params.has(k));
          expect(
            undeclared,
            `${label} sends undeclared params (raw: ${call.raw})`,
          ).toEqual([]);
        });
      }
    }
  });
}

describe('endpoint catalog: every call resolves to a real OpenAPI operation', () => {
  for (const file of SCANNED_FILES) {
    describeCalls(file, resolveCalls(file), 'scoped');
  }
});

describe('endpoint catalog: every served-project-prefix call resolves to a real OpenAPI operation', () => {
  for (const file of PROJECT_PREFIX_SCANNED_FILES) {
    describeCalls(
      `${file} (projectPrefix)`,
      resolveCalls(file, PROJECT_PREFIX_MARKER),
      'scoped',
    );
  }
});

describe('endpoint catalog: every GLOBAL call resolves to a real OpenAPI operation', () => {
  for (const file of GLOBAL_SCANNED_FILES) {
    describeCalls(file, resolveCalls(file, '${globalApi()}'), 'global');
  }
});

describe('endpoint catalog: the pending-route list', () => {
  it('holds only routes some scanned file calls', () => {
    expect([...PENDING.keys()].filter((r) => !pendingSeen.has(r))).toEqual([]);
  });
});

describe('findOperation matching', () => {
  it('does not let a literal sibling route (/projects/combine/{job_id}) shadow a project-scoped one', () => {
    expect(findOperation('/clusters', 'GET')?.openApiPath).toBe(
      '/curation/projects/{project}/clusters',
    );
  });

  it('a frontend wildcard matches only an OpenAPI path parameter, never a literal segment', () => {
    // `/crops/{id}/regions` must not resolve to `/crops/batch_regions`.
    expect(findOperation('/crops/*/regions', 'PUT')?.openApiPath).toBe(
      '/curation/projects/{project}/crops/{crop_id}/regions',
    );
    expect(findOperation('/crops/batch_regions', 'PUT')?.openApiPath).toBe(
      '/curation/projects/{project}/crops/batch_regions',
    );
  });

  it('a wildcard resolves to the path-parameter route, not a literal sibling (/active, /tabs)', () => {
    expect(findOperation('/prompt_packs/*', 'GET')?.openApiPath).toBe(
      '/curation/projects/{project}/prompt_packs/{name}',
    );
    expect(findOperation('/review/*', 'GET')?.openApiPath).toBe(
      '/curation/projects/{project}/review/{tab}',
    );
    expect(findOperation('/prompt_packs/active', 'GET')?.openApiPath).toBe(
      '/curation/projects/{project}/prompt_packs/active',
    );
  });

  it('still reports a missing operation as null (the removed singular region write)', () => {
    expect(findOperation('/crops/*/region', 'PUT')).toBeNull();
    expect(findOperation('/crops/batch_region', 'PUT')).toBeNull();
  });
});

describe('endpoint catalog: query keys the scanner cannot resolve', () => {
  it('are exactly the named UNRESOLVED_QUERY entries', () => {
    expect([...unresolvedSeen].sort()).toEqual([...UNRESOLVED_QUERY].sort());
  });
});

/** The members of an interface of the generated `contracts/ts/libraryWire.ts`. */
function members(name: string): string[] {
  const wire = readFileSync(
    path.resolve(srcRoot, '..', '..', 'contracts', 'ts', 'libraryWire.ts'),
    'utf-8',
  );
  const body = new RegExp(`export interface ${name} \\{([^}]*)\\}`).exec(wire)?.[1] ?? '';
  return [...body.matchAll(/^\s*(\w+)\??:/gm)].map((m) => m[1]);
}

describe('endpoint catalog: the library filter keys', () => {
  it('are exactly the members of the generated LibraryFilter and NeighboursQuery types', () => {
    expect(members('LibraryFilter')).toEqual(LIBRARY_FILTER_KEYS);
    expect(members('NeighboursQuery').sort()).toEqual(
      [
        ...LIBRARY_FILTER_KEYS,
        'context',
        'order',
        'q',
        'example_image_id',
        'reach',
      ].sort(),
    );
    expect(members('TimelineLocateQuery').filter((k) => k !== 'date')).toEqual([
      ...LIBRARY_FILTER_KEYS,
      'image_id',
      'granularity',
    ]);
  });

  it('the playback and search keys are members of the generated PlaybackQuery and SearchQuery', () => {
    expect(members('PlaybackQuery')).toEqual(PLAYBACK_KEYS);
    expect(
      members('SearchQuery')
        .filter((k) => k !== 'example_image_id')
        .sort(),
    ).toEqual([...LIBRARY_SEARCH_KEYS].sort());
  });
});
