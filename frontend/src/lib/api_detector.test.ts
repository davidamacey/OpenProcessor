/**
 * v0.4.0 detector wrappers: method, project-scoped URL, query and body
 * through the real `apiFetch` (fetch stubbed).
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { API_PREFIX, setScopedPrefix } from '$lib/api';
import { ApiError } from '$lib/api_errors';
import {
  createIngestProfile,
  detectorErrorLines,
  getDetectionsSummary,
  getIngestPolicy,
  getIngestProfile,
  getIngestProfileRevision,
  getIngestProfileRevisions,
  getIngestProfileSchema,
  previewIngestPolicy,
  putIngestPolicy,
  rollbackIngestProfile,
  saveIngestProfile,
  seedFromDetector,
  validateIngestProfile,
} from '$lib/api_detector';

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

const PROJECT = `${API_PREFIX}/projects/alpha`;

afterEach(() => {
  vi.unstubAllGlobals();
  setScopedPrefix(API_PREFIX);
});

function capture(body: unknown = {}, status = 200) {
  const fetchMock = vi.fn().mockResolvedValue(json(body, status));
  vi.stubGlobal('fetch', fetchMock);
  return () => {
    const [url, init] = fetchMock.mock.calls[0]! as [string, RequestInit];
    return {
      url: String(url),
      method: init.method ?? 'GET',
      body: init.body ? JSON.parse(String(init.body)) : undefined,
    };
  };
}

describe('seedFromDetector', () => {
  it('always sends dry_run and omits names / group unless set', async () => {
    setScopedPrefix(PROJECT);
    const last = capture();
    await seedFromDetector({ dry_run: true });
    expect(last()).toEqual({
      url: `${PROJECT}/classes/seed_from_detector`,
      method: 'POST',
      body: { dry_run: true },
    });
  });

  it('sends the chosen names and the group', async () => {
    setScopedPrefix(PROJECT);
    const last = capture();
    await seedFromDetector({ dry_run: false, names: ['widget'], group: 'g' });
    expect(last().body).toEqual({ dry_run: false, names: ['widget'], group: 'g' });
  });
});

describe('ingest policy', () => {
  it('GET reads the project policy', async () => {
    setScopedPrefix(PROJECT);
    const last = capture({ revision: 0 });
    await getIngestPolicy();
    expect(last()).toMatchObject({ url: `${PROJECT}/ingest/policy`, method: 'GET' });
  });

  it('PUT carries expected_revision with the draft', async () => {
    setScopedPrefix(PROJECT);
    const last = capture({ revision: 3 });
    await putIngestPolicy({ embedding: { mode: 'selected' }, expected_revision: 2 });
    expect(last()).toEqual({
      url: `${PROJECT}/ingest/policy`,
      method: 'PUT',
      body: { embedding: { mode: 'selected' }, expected_revision: 2 },
    });
  });

  it('preview POSTs the draft body only', async () => {
    setScopedPrefix(PROJECT);
    const last = capture({});
    await previewIngestPolicy({ embedding: { mode: 'all' } });
    expect(last()).toEqual({
      url: `${PROJECT}/ingest/policy/preview`,
      method: 'POST',
      body: { embedding: { mode: 'all' } },
    });
  });
});

const BODY = {
  detectors: [
    {
      model: 'yolo11_small_trt',
      version: '1',
      input_size: null,
      labels_path: '',
      confidence_floor: null,
      batch_limit: null,
      output: 'fused' as const,
    },
  ],
};

describe('ingest profile editor routes', () => {
  it('reads the schema, one profile, its revisions and one revision', async () => {
    setScopedPrefix(PROJECT);
    let last = capture({ fields: [], max_detectors: 3 });
    await getIngestProfileSchema();
    expect(last()).toMatchObject({
      url: `${PROJECT}/ingest_profiles/schema`,
      method: 'GET',
    });
    last = capture({});
    await getIngestProfile('my profile');
    expect(last().url).toBe(`${PROJECT}/ingest_profiles/my%20profile`);
    last = capture({});
    await getIngestProfileRevisions('p');
    expect(last().url).toBe(`${PROJECT}/ingest_profiles/p/revisions`);
    last = capture({});
    await getIngestProfileRevision('p', 2);
    expect(last().url).toBe(`${PROJECT}/ingest_profiles/p/revisions/2`);
  });

  it('create POSTs name, description and body', async () => {
    setScopedPrefix(PROJECT);
    const last = capture({}, 201);
    await createIngestProfile({ name: 'p', description: '', body: BODY });
    expect(last()).toEqual({
      url: `${PROJECT}/ingest_profiles`,
      method: 'POST',
      body: { name: 'p', description: '', body: BODY },
    });
  });

  it('save PUTs the list with expected_revision', async () => {
    setScopedPrefix(PROJECT);
    const last = capture({});
    await saveIngestProfile('p', { expected_revision: 4, description: null, body: BODY });
    expect(last()).toEqual({
      url: `${PROJECT}/ingest_profiles/p`,
      method: 'PUT',
      body: { expected_revision: 4, description: null, body: BODY },
    });
  });

  it('validate POSTs the draft and says whether it is for activation', async () => {
    setScopedPrefix(PROJECT);
    let last = capture({});
    await validateIngestProfile({ name: null, body: BODY });
    expect(last()).toEqual({
      url: `${PROJECT}/ingest_profiles/validate?for_activation=false`,
      method: 'POST',
      body: { name: null, body: BODY },
    });
    last = capture({});
    await validateIngestProfile({ name: null, body: BODY }, true);
    expect(last().url).toBe(`${PROJECT}/ingest_profiles/validate?for_activation=true`);
  });

  it('rollback POSTs expected_active', async () => {
    setScopedPrefix(PROJECT);
    const last = capture({});
    await rollbackIngestProfile({ expected_active: { name: 'p', revision: 1 } });
    expect(last()).toEqual({
      url: `${PROJECT}/ingest_profiles/active/rollback`,
      method: 'POST',
      body: { expected_active: { name: 'p', revision: 1 } },
    });
  });
});

describe('getDetectionsSummary', () => {
  it('sends the shared filter as repeated keys', async () => {
    setScopedPrefix(PROJECT);
    const last = capture({});
    await getDetectionsSummary({ class_name: ['a', 'b'], embedding_state: ['failed'] });
    expect(last().url).toBe(
      `${PROJECT}/detections/summary?class_name=a&class_name=b&embedding_state=failed`,
    );
  });

  it('sends no query without a filter', async () => {
    setScopedPrefix(PROJECT);
    const last = capture({});
    await getDetectionsSummary();
    expect(last().url).toBe(`${PROJECT}/detections/summary`);
  });
});

describe('detectorErrorLines', () => {
  it('shows the served message then each reason verbatim', () => {
    const e = new ApiError(422, 'u', {
      detail: {
        error: 'detector_not_servable',
        message: 'This detector cannot be served.',
        reasons: ['no labels file', 'input size must be 640'],
      },
    });
    expect(detectorErrorLines(e)).toEqual([
      'This detector cannot be served.',
      'no labels file',
      'input size must be 640',
    ]);
  });

  it('renders every served reason as served, none dropped for resembling the message', () => {
    const e = new ApiError(422, 'u', {
      detail: {
        error: 'detector_not_servable',
        message: 'det_v2 is not ready',
        reasons: ['det_v2 is not ready'],
      },
    });
    expect(detectorErrorLines(e)).toEqual(['det_v2 is not ready', 'det_v2 is not ready']);
  });

  it('names the unknown detector labels of a seed refusal', () => {
    const e = new ApiError(422, 'u', {
      detail: {
        error: 'unknown_detector_names',
        message: 'Some names are not detector labels.',
        unknown_names: ['gizmo'],
      },
    });
    expect(detectorErrorLines(e)).toEqual([
      'Some names are not detector labels.',
      'Unknown: gizmo',
    ]);
  });

  it('falls back to a plain string detail', () => {
    expect(detectorErrorLines(new ApiError(503, 'u', { detail: 'down' }))).toEqual([
      'down',
    ]);
  });
});
