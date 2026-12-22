import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { finishDirectUpload, signDirectUpload } from '$lib/api_ingest';
import { directUpload, RETRY_WAIT_MS, uploadTimeoutMs } from './directUpload';
import { DIRECT_REJECTION_TEXT } from './directUploadCopy';
import { FakeXhr } from '$lib/test/fakeXhr';
import type {
  CurationBatchIngestResponse,
  DirectUploadFinishResponse,
  DirectUploadSignResponse,
  IngestImageResponse,
} from '$contracts/ts/curationWire';

vi.mock('$lib/api_ingest', () => ({
  signDirectUpload: vi.fn(),
  finishDirectUpload: vi.fn(),
}));

const fetchMock = vi.fn();

beforeEach(() => {
  vi.stubGlobal('fetch', fetchMock);
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.resetAllMocks();
  FakeXhr.onSend = null;
});

const SUMMARY: CurationBatchIngestResponse['summary'] = {
  successful: 0,
  duplicates: 0,
  failed: 0,
  crops_indexed: 0,
  n_embedded: 0,
  n_not_embedded: 0,
  n_embed_failed: 0,
  n_filtered: 0,
  detector_failures: 0,
  indexed_global: 0,
  indexed_vehicles: 0,
  indexed_people: 0,
  indexed_faces: 0,
  indexed_ocr: 0,
  near_duplicates: 0,
};

function ingested(identifier: string, imageId: string): IngestImageResponse {
  return {
    status: 'success',
    image_id: imageId,
    image_path: `/store/${imageId}.jpg`,
    imohash: 'h',
    n_crops: 1,
    n_regions: 1,
    error: null,
    error_kind: null,
    source_identifier: identifier,
    refreshed: false,
    human_geometry_kept: 0,
    n_embedded: 1,
    n_not_embedded: 0,
    n_embed_failed: 0,
    n_filtered: 0,
    detector_errors: [],
  };
}

function finishAnswer(
  results: IngestImageResponse[],
  rejected: DirectUploadFinishResponse['rejected'] = [],
): DirectUploadFinishResponse {
  return {
    ingest: { status: 'success', summary: SUMMARY, results },
    rejected,
  };
}

function postFile(index: number, key: string): DirectUploadSignResponse['files'][number] {
  return {
    index,
    key,
    post: {
      url: 'https://bucket.example/upload',
      fields: { key, policy: 'p', 'x-amz-signature': 's' },
    },
  };
}

function mkReq(...files: File[]): {
  files: File[];
  identifiers: string[];
  source: string;
} {
  return { files, identifiers: files.map((f) => `upload/${f.name}`), source: 'upload' };
}

function sign(files: DirectUploadSignResponse['files']): void {
  vi.mocked(signDirectUpload).mockResolvedValue({
    upload_id: 'a'.repeat(32),
    expires_at: '2026-01-01T00:00:00Z',
    files,
  });
}

function hangUntilAborted(_url: string, init: RequestInit): Promise<Response> {
  return new Promise((_resolve, reject) => {
    init.signal?.addEventListener('abort', () =>
      reject(init.signal?.reason ?? new DOMException('Aborted', 'AbortError')),
    );
  });
}

describe('directUpload', () => {
  it('sends a small file as one POST form with the file last, then finishes it', async () => {
    const file = new File(['abc'], 'a.jpg', { type: 'image/jpeg' });
    sign([postFile(0, 'incoming/p/u/0.jpg')]);
    fetchMock.mockResolvedValue(new Response(null, { status: 204 }));
    vi.mocked(finishDirectUpload).mockResolvedValue(
      finishAnswer([ingested('upload/a.jpg', 'img1')]),
    );

    const res = await directUpload(mkReq(file));

    expect(vi.mocked(signDirectUpload).mock.calls[0]![0]).toEqual({
      files: [{ name: 'a.jpg', size: 3, content_type: 'image/jpeg' }],
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe('https://bucket.example/upload');
    expect(init.method).toBe('POST');
    const names = [...(init.body as FormData).keys()];
    expect(names).toEqual(['key', 'policy', 'x-amz-signature', 'file']);
    expect((init.body as FormData).get('policy')).toBe('p');
    expect(vi.mocked(finishDirectUpload).mock.calls[0]![0]).toBe('a'.repeat(32));
    expect(vi.mocked(finishDirectUpload).mock.calls[0]![1]).toEqual({
      files: [
        {
          index: 0,
          name: 'a.jpg',
          identifier: 'upload/a.jpg',
          multipart_id: null,
          parts: null,
        },
      ],
      source: 'upload',
    });
    expect(res.results).toHaveLength(1);
    expect(res.results[0]!.status).toBe('success');
    expect(res.results[0]!.source_identifier).toBe('upload/a.jpg');
  });

  it('names the skipped stages in the finish request', async () => {
    const file = new File(['abc'], 'a.jpg', { type: 'image/jpeg' });
    sign([postFile(0, 'incoming/p/u/0.jpg')]);
    fetchMock.mockResolvedValue(new Response(null, { status: 204 }));
    vi.mocked(finishDirectUpload).mockResolvedValue(
      finishAnswer([ingested('upload/a.jpg', 'img1')]),
    );

    await directUpload({ ...mkReq(file), stages: { ocr: false } });

    expect(vi.mocked(finishDirectUpload).mock.calls[0]![1]).toMatchObject({
      stages: { ocr: false },
    });
  });

  it('sends a three-part file as three PUTs and finishes with the ETags in order', async () => {
    const file = new File(['012345678'], 'big.jpg', { type: 'image/jpeg' });
    sign([
      {
        index: 0,
        key: 'incoming/p/u/0.jpg',
        multipart_id: 'mp-1',
        part_size: 4,
        parts: [
          { number: 1, url: 'https://bucket.example/p1' },
          { number: 2, url: 'https://bucket.example/p2' },
          { number: 3, url: 'https://bucket.example/p3' },
        ],
      },
    ]);
    fetchMock.mockImplementation(async (url: string) => {
      const n = url.slice(-1);
      return new Response(null, { status: 200, headers: { ETag: `"etag-${n}"` } });
    });
    vi.mocked(finishDirectUpload).mockResolvedValue(
      finishAnswer([ingested('upload/a.jpg', 'img1')]),
    );

    await directUpload(mkReq(file));

    expect(fetchMock).toHaveBeenCalledTimes(3);
    const sizes = fetchMock.mock.calls.map(([, init]) => (init.body as Blob).size);
    expect(sizes).toEqual([4, 4, 1]);
    expect(fetchMock.mock.calls.every(([, init]) => init.method === 'PUT')).toBe(true);
    expect(vi.mocked(finishDirectUpload).mock.calls[0]![1]).toEqual({
      files: [
        {
          index: 0,
          name: 'big.jpg',
          identifier: 'upload/big.jpg',
          multipart_id: 'mp-1',
          parts: [
            { number: 1, etag: '"etag-1"' },
            { number: 2, etag: '"etag-2"' },
            { number: 3, etag: '"etag-3"' },
          ],
        },
      ],
      source: 'upload',
    });
  });

  it('retries a part that fails twice and then works', async () => {
    vi.useFakeTimers();
    const file = new File(['abc'], 'a.jpg', { type: 'image/jpeg' });
    sign([postFile(0, 'incoming/p/u/0.jpg')]);
    fetchMock
      .mockResolvedValueOnce(new Response('nope', { status: 500 }))
      .mockResolvedValueOnce(new Response('nope', { status: 503 }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }));
    vi.mocked(finishDirectUpload).mockResolvedValue(
      finishAnswer([ingested('upload/a.jpg', 'img1')]),
    );

    const run = directUpload(mkReq(file));
    await vi.advanceTimersByTimeAsync(RETRY_WAIT_MS.reduce((a, b) => a + b, 0));
    const res = await run;

    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(res.results[0]!.status).toBe('success');
  });

  it('fails a file whose part fails three times with the storage text and finishes the others', async () => {
    vi.useFakeTimers();
    const bad = new File(['abc'], 'bad.jpg', { type: 'image/jpeg' });
    const good = new File(['xyz'], 'good.jpg', { type: 'image/jpeg' });
    sign([postFile(0, 'incoming/p/u/0.jpg'), postFile(1, 'incoming/p/u/1.jpg')]);
    fetchMock.mockImplementation(async (_url: string, init: RequestInit) => {
      const file = (init.body as FormData).get('file') as File;
      return file.name === 'bad.jpg'
        ? new Response('<Error><Message>Access Denied</Message></Error>', {
            status: 403,
          })
        : new Response(null, { status: 204 });
    });
    vi.mocked(finishDirectUpload).mockResolvedValue(
      finishAnswer([ingested('upload/good.jpg', 'img2')]),
    );

    const run = directUpload(mkReq(bad, good));
    await vi.advanceTimersByTimeAsync(RETRY_WAIT_MS.reduce((a, b) => a + b, 0));
    const res = await run;

    expect(fetchMock).toHaveBeenCalledTimes(4);
    expect(
      vi.mocked(finishDirectUpload).mock.calls[0]![1].files.map((f) => f.index),
    ).toEqual([1]);
    const byId = new Map(res.results.map((r) => [r.source_identifier, r]));
    expect(byId.get('upload/bad.jpg')!.status).toBe('failed');
    expect(byId.get('upload/bad.jpg')!.error).toBe('Access Denied');
    expect(byId.get('upload/good.jpg')!.status).toBe('success');
  });

  it('stops at once when the run is aborted: no further request and no finish', async () => {
    const a = new File(['abc'], 'a.jpg', { type: 'image/jpeg' });
    const b = new File(['xyz'], 'b.jpg', { type: 'image/jpeg' });
    sign([postFile(0, 'incoming/p/u/0.jpg'), postFile(1, 'incoming/p/u/1.jpg')]);
    fetchMock.mockImplementation(hangUntilAborted);
    const ctl = new AbortController();

    const run = directUpload(mkReq(a, b), ctl.signal);
    const settled = run.catch((e: unknown) => e);
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    ctl.abort();
    expect(await settled).toMatchObject({ name: 'AbortError' });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(finishDirectUpload).not.toHaveBeenCalled();
  });

  it('aborts a request that never answers at its time limit and counts one failed attempt', async () => {
    vi.useFakeTimers();
    const file = new File(['abc'], 'a.jpg', { type: 'image/jpeg' });
    sign([postFile(0, 'incoming/p/u/0.jpg')]);
    fetchMock.mockImplementation(hangUntilAborted);

    const run = directUpload(mkReq(file));
    await vi.advanceTimersByTimeAsync(uploadTimeoutMs(3));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(RETRY_WAIT_MS[0]!);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(
      uploadTimeoutMs(3) * 2 + RETRY_WAIT_MS[1]! + RETRY_WAIT_MS[0]!,
    );
    const res = await run;

    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(finishDirectUpload).not.toHaveBeenCalled();
    expect(res.results[0]!.status).toBe('failed');
    expect(res.results[0]!.error).toMatch(/did not answer in time/);
  });

  it('turns a rejected file of the finish answer into a failed result with its error', async () => {
    const file = new File(['abc'], 'a.jpg', { type: 'image/jpeg' });
    sign([postFile(0, 'incoming/p/u/0.jpg')]);
    fetchMock.mockResolvedValue(new Response(null, { status: 204 }));
    vi.mocked(finishDirectUpload).mockResolvedValue(
      finishAnswer([], [{ index: 0, name: 'a.jpg', error: 'too_large' }]),
    );

    const res = await directUpload(mkReq(file));

    expect(res.results).toHaveLength(1);
    expect(res.results[0]).toMatchObject({
      status: 'failed',
      error: DIRECT_REJECTION_TEXT.too_large,
      error_kind: 'too_large',
      source_identifier: 'upload/a.jpg',
    });
  });

  it('answers the ingest results exactly as served: no identifier is rewritten', async () => {
    const file = new File(['abc'], 'a.jpg', { type: 'image/jpeg' });
    sign([postFile(0, 'incoming/p/u/0.jpg')]);
    fetchMock.mockResolvedValue(new Response(null, { status: 204 }));
    const served = ingested('s3://bucket/incoming/p/u/0.jpg#etag=abc', 'img1');
    vi.mocked(finishDirectUpload).mockResolvedValue(finishAnswer([served]));

    const res = await directUpload(mkReq(file));

    expect(res.results).toEqual([served]);
  });

  it('sends the run source with the finish', async () => {
    const file = new File(['abc'], 'a.jpg', { type: 'image/jpeg' });
    sign([postFile(0, 'incoming/p/u/0.jpg')]);
    fetchMock.mockResolvedValue(new Response(null, { status: 204 }));
    vi.mocked(finishDirectUpload).mockResolvedValue(
      finishAnswer([ingested('upload/a.jpg', 'img1')]),
    );

    await directUpload({ ...mkReq(file), source: 'archive_2024' });

    expect(vi.mocked(finishDirectUpload).mock.calls[0]![1].source).toBe('archive_2024');
  });

  it('names the CORS refusal when the browser blocks the request', async () => {
    vi.useFakeTimers();
    const file = new File(['abc'], 'a.jpg', { type: 'image/jpeg' });
    sign([postFile(0, 'incoming/p/u/0.jpg')]);
    fetchMock.mockRejectedValue(new TypeError('Failed to fetch'));

    const run = directUpload(mkReq(file));
    await vi.advanceTimersByTimeAsync(RETRY_WAIT_MS.reduce((a, b) => a + b, 0));
    const res = await run;

    expect(res.results[0]!.error).toBe('the storage bucket refused the upload (CORS)');
  });
});

describe('directUpload progress', () => {
  it("reports the share of the chunk's bytes that reached the bucket", async () => {
    vi.stubGlobal('XMLHttpRequest', FakeXhr);
    FakeXhr.onSend = (xhr) => {
      xhr.progress(1, 2);
      xhr.answer(204, '');
    };
    sign([postFile(0, 'incoming/p/u/0.jpg'), postFile(1, 'incoming/p/u/1.jpg')]);
    vi.mocked(finishDirectUpload).mockResolvedValue(finishAnswer([]));
    const fractions: number[] = [];

    await directUpload(
      mkReq(new File(['aaaa'], 'a.jpg'), new File(['bbbb'], 'b.jpg')),
      undefined,
      (f) => fractions.push(f),
    );

    expect(fractions).toEqual([0.25, 0.5, 0.75, 1]);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
