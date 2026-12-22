/**
 * The detector-upload calls (`/models/upload`, `/models/export/{task_id}`, `/models/exports`,
 * `/models/`, load, unload, delete): core routes, so no project scope in the path.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, apiErrorText } from '$lib/api_errors';
import {
  deleteServedModel,
  getExportTask,
  listExportTasks,
  listServedModels,
  loadServedModel,
  unloadServedModel,
  uploadDetector,
} from '$lib/api_models';

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}

function capture(body: unknown = {}, status = 200) {
  const fetchMock = vi.fn().mockResolvedValue(json(body, status));
  vi.stubGlobal('fetch', fetchMock);
  return () => {
    const [url, init] = fetchMock.mock.calls[0]! as [string, RequestInit];
    return { url, init };
  };
}

afterEach(() => vi.unstubAllGlobals());

describe('uploadDetector', () => {
  it('posts the file, the name and the purpose as multipart to /models/upload', async () => {
    const sent = capture({ task_id: 't1' });
    const file = new File(['x'], 'plates.onnx');
    await uploadDetector(file, 'plates_v2', '  reads number plates  ');
    const { url, init } = sent();
    expect(url).toBe('/models/upload');
    expect(init.method).toBe('POST');
    const fd = init.body as FormData;
    expect((fd.get('file') as File).name).toBe('plates.onnx');
    expect(fd.get('served_name')).toBe('plates_v2');
    expect(fd.get('purpose')).toBe('reads number plates');
    expect(fd.has('max_batch')).toBe(false);
  });

  it('leaves the name out when none was typed, so the server names it', async () => {
    const sent = capture({ task_id: 't1' });
    await uploadDetector(new File(['x'], 'a.pt'), '  ', 'finds widgets');
    expect((sent().init.body as FormData).has('served_name')).toBe(false);
  });

  it('a 409 name-taken keeps the server sentence', async () => {
    capture({ detail: 'A model named plates_v2 already exists.' }, 409);
    const e = await uploadDetector(
      new File(['x'], 'a.pt'),
      'plates_v2',
      'finds widgets',
    ).catch((x: unknown) => x);
    expect(e).toBeInstanceOf(ApiError);
    expect(apiErrorText(e)).toBe('A model named plates_v2 already exists.');
  });
});

describe('the model calls', () => {
  it('follows a task by its id', async () => {
    const sent = capture({ task_id: 'a/b' });
    await getExportTask('a/b');
    expect(sent().url).toBe('/models/export/a%2Fb');
  });

  it('lists the tasks and the models', async () => {
    const sent = capture([]);
    await listExportTasks();
    expect(sent().url).toBe('/models/exports');
    const sent2 = capture({ models: [] });
    await listServedModels();
    expect(sent2().url).toBe('/models/');
  });

  it('loads, unloads and deletes by name', async () => {
    let sent = capture({});
    await loadServedModel('m 1');
    expect([sent().url, sent().init.method]).toEqual(['/models/m%201/load', 'POST']);
    sent = capture({});
    await unloadServedModel('m');
    expect([sent().url, sent().init.method]).toEqual(['/models/m/unload', 'POST']);
    sent = capture({});
    await deleteServedModel('m');
    expect([sent().url, sent().init.method]).toEqual(['/models/m', 'DELETE']);
  });
});
