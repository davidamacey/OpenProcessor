/**
 * Dataset-import wrappers: every route is scoped, every
 * body is sent as given (no `project` key, delta 15), and the structured
 * `ConfigErrorDetail` refusal surfaces its served `message`.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/api_jobs', () => ({ getJob: vi.fn() }));
import { getJob } from '$lib/api_jobs';
import { API_PREFIX } from '$lib/api';
import {
  cancelDatasetImport,
  datasetErrorDetail,
  getDatasetFormats,
  getDatasetImport,
  getDatasetImportEntries,
  getDatasetImportIssues,
  listDatasetImports,
  previewDataset,
  resumeDatasetImport,
  startDatasetImport,
  undoDatasetImport,
  uploadDatasetArchive,
} from '$lib/api_datasetImport';
import { ApiError, apiErrorText } from '$lib/api_errors';
import {
  cancelReprocessJob,
  getReprocessJob,
  reprocessBatch,
  reprocessCrop,
  runServedNextStep,
} from '$lib/api_reprocess';

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

function capture(body: unknown = {}, status = 200) {
  const fetchMock = vi.fn().mockResolvedValue(json(body, status));
  vi.stubGlobal('fetch', fetchMock);
  return () => {
    const [url, init] = fetchMock.mock.calls[0]! as [string, RequestInit];
    return {
      url: String(url),
      method: init.method ?? 'GET',
      body:
        init.body instanceof FormData
          ? init.body
          : init.body
            ? JSON.parse(String(init.body))
            : undefined,
    };
  };
}

const P = API_PREFIX;
const ID = 'imp_1';

describe('W10 wrappers hit the scoped routes', () => {
  it('formats / list / get / issues / entries are GETs with their query', async () => {
    let sent = capture();
    await getDatasetFormats();
    expect(sent()).toMatchObject({ url: `${P}/datasets/formats`, method: 'GET' });

    sent = capture({ items: [], total: 0, page: 1, page_size: 50 });
    await listDatasetImports({ page: 2, page_size: 25, status: 'failed' });
    expect(sent().url).toBe(`${P}/datasets/imports?page=2&page_size=25&status=failed`);

    sent = capture();
    await getDatasetImport('imp/1');
    expect(sent().url).toBe(`${P}/datasets/imports/imp%2F1`);

    sent = capture();
    await getDatasetImportIssues(ID, {
      code: 'label_file_missing',
      page: 1,
      page_size: 20,
    });
    expect(sent().url).toBe(
      `${P}/datasets/imports/${ID}/issues?code=label_file_missing&page=1&page_size=20`,
    );

    sent = capture();
    await getDatasetImportEntries(ID, {
      split: 'test',
      label_state: 'negative',
      status: null,
      cursor: 'c1',
    });
    expect(sent().url).toBe(
      `${P}/datasets/imports/${ID}/entries?split=test&label_state=negative&cursor=c1`,
    );
  });

  it('preview and start POST the body verbatim, with no project key', async () => {
    const body = {
      source: { path: '/data/x', format: 'auto' },
      mapping: [{ dataset_class: 'Widget', action: 'map', class_id: 2 }],
      accept_suggestions: false,
      options: { processing: 'none' },
    };
    let sent = capture();
    await previewDataset(body);
    expect(sent()).toEqual({ url: `${P}/datasets/preview`, method: 'POST', body });
    expect(sent().body).not.toHaveProperty('project');

    sent = capture();
    await startDatasetImport({ ...body, expected_import_key: 'k' });
    expect(sent()).toEqual({
      url: `${P}/datasets/imports`,
      method: 'POST',
      body: { ...body, expected_import_key: 'k' },
    });
  });

  it('cancel / resume / undo', async () => {
    let sent = capture();
    await cancelDatasetImport(ID);
    expect(sent()).toMatchObject({
      url: `${P}/datasets/imports/${ID}/cancel`,
      method: 'POST',
    });
    sent = capture();
    await resumeDatasetImport(ID);
    expect(sent()).toMatchObject({
      url: `${P}/datasets/imports/${ID}/resume`,
      method: 'POST',
    });
    sent = capture();
    await undoDatasetImport(ID, {
      dry_run: true,
      remove_images: true,
      deprecate_created_classes: false,
    });
    expect(sent()).toEqual({
      url: `${P}/datasets/imports/${ID}/undo`,
      method: 'POST',
      body: { dry_run: true, remove_images: true, deprecate_created_classes: false },
    });
  });

  it('upload sends one multipart `file` part, then follows the extraction job to its result', async () => {
    const sent = capture({ upload_id: 'u', job_id: 'j1', status: 'queued' });
    vi.mocked(getJob).mockResolvedValue({
      id: 'j1',
      status: 'completed',
      result: { upload_id: 'u', dataset_path: '/up/x', bytes: 3, files: 1 },
    } as never);
    const file = new File(['abc'], 'set.zip');
    const res = await uploadDatasetArchive(file);
    const s = sent();
    expect(s.url).toBe(`${P}/datasets/uploads`);
    expect(s.method).toBe('POST');
    expect((s.body as FormData).get('file')).toBeInstanceOf(File);
    expect(getJob).toHaveBeenCalledWith('j1', undefined);
    expect(res.dataset_path).toBe('/up/x');
  });

  it('a failed extraction job rejects with the job’s own message', async () => {
    capture({ upload_id: 'u', job_id: 'j1', status: 'queued' });
    vi.mocked(getJob).mockResolvedValue({
      id: 'j1',
      status: 'failed',
      result: null,
      error_message: 'not an archive',
    } as never);
    await expect(uploadDatasetArchive(new File(['x'], 'a.zip'))).rejects.toThrow(
      'not an archive',
    );
  });

  it('a served next step runs its method against its path under the prefix', async () => {
    const sent = capture();
    await runServedNextStep({
      action: 'cluster_regions',
      method: 'post',
      path: '/clusters/runs',
      reason: 'r',
      body: { target: 'region_box' },
    });
    // The body is the one the step served.
    expect(sent()).toMatchObject({
      url: `${P}/clusters/runs`,
      method: 'POST',
      body: { target: 'region_box' },
    });
  });

  it('a served next step with no body to send sends none', async () => {
    const sent = capture();
    await runServedNextStep({
      action: 'refresh',
      method: 'post',
      path: '/refresh',
      reason: 'r',
      body: null,
    });
    expect(sent()).toMatchObject({ url: `${P}/refresh`, method: 'POST' });
    expect(sent().body).toBeUndefined();
  });

  it('never builds a body the step did not serve', async () => {
    const sent = capture();
    await runServedNextStep({
      action: 'cluster_regions',
      method: 'post',
      path: '/clusters/runs',
      reason: 'r',
      body: null,
    });
    expect(sent().body).toBeUndefined();
  });

  it('reprocess batch, single crop, job read and cancel', async () => {
    let sent = capture();
    await reprocessBatch({
      targets: { crop_ids: ['c1'] },
      scopes: ['region'],
      region_mode: 'redetect',
      dry_run: true,
    });
    expect(sent()).toEqual({
      url: `${P}/reprocess`,
      method: 'POST',
      body: {
        targets: { crop_ids: ['c1'] },
        scopes: ['region'],
        region_mode: 'redetect',
        dry_run: true,
      },
    });
    sent = capture();
    await reprocessCrop('c 1', { scopes: ['vlm'], dry_run: false });
    expect(sent()).toEqual({
      url: `${P}/crops/c%201/reprocess`,
      method: 'POST',
      body: { scopes: ['vlm'], dry_run: false },
    });
    sent = capture();
    await getReprocessJob('j1');
    expect(sent()).toMatchObject({ url: `${P}/reprocess/jobs/j1`, method: 'GET' });
    sent = capture();
    await cancelReprocessJob('j1');
    expect(sent()).toMatchObject({
      url: `${P}/reprocess/jobs/j1/cancel`,
      method: 'POST',
    });
  });
});

describe('datasetErrorDetail / apiErrorText', () => {
  it('reads the structured detail and prefers its served message', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        json(
          {
            detail: {
              error: 'class_mapping_incomplete',
              message: 'Two classes still need a mapping.',
              unmapped: ['sprocket', 'cog'],
            },
          },
          422,
        ),
      ),
    );
    const err = await startDatasetImport({
      source: { path: '/x', format: 'auto' },
      mapping: [],
      accept_suggestions: false,
      options: {},
    }).catch((e: unknown) => e);
    expect(datasetErrorDetail(err)).toMatchObject({
      error: 'class_mapping_incomplete',
      unmapped: ['sprocket', 'cog'],
    });
    expect(apiErrorText(err)).toBe('Two classes still need a mapping.');
  });

  it('falls back to the generic detail for an unstructured error', () => {
    const e = new ApiError(400, '/x', { detail: 'bad body' });
    expect(datasetErrorDetail(e)).toBeNull();
    expect(apiErrorText(e)).toBe('bad body');
    expect(apiErrorText(new Error('network down'))).toBe('network down');
  });
});
