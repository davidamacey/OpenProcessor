/**
 * Upload a chunk of photos straight to the store's bucket (the served `upload.direct`): the
 * backend signs, the browser sends, the backend finishes and ingests. It has the signature of
 * `ingestUpload`, so the run controller (chunks, concurrency, pause, cancel) is unchanged, and
 * it answers with the same `BatchIngestResponse` shape.
 *
 * Sources: the S3 presigned POST form (fields first, the `file` field last):
 * https://docs.aws.amazon.com/AmazonS3/latest/API/sigv4-HTTPPOSTForms.html and
 * https://docs.aws.amazon.com/AmazonS3/latest/API/RESTObjectPOST.html; multipart parts, whose
 * `ETag` response header the browser reads only when the bucket's CORS rule exposes it:
 * https://docs.aws.amazon.com/AmazonS3/latest/userguide/cors.html; `fetch` with `FormData`
 * (the browser sets the multipart boundary):
 * https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API/Using_Fetch#uploading_a_file;
 * `AbortSignal.any`: https://developer.mozilla.org/en-US/docs/Web/API/AbortSignal/any_static.
 */
import { finishDirectUpload, signDirectUpload } from '$lib/api_ingest';
import type {
  BatchIngestResponse,
  BatchIngestSummary,
  DirectUploadFinishFile,
  DirectUploadMultipartFile,
  DirectUploadPostFile,
  DirectUploadRejected,
  DirectUploadSignResponse,
  IngestImageResult,
  IngestUploadRequest,
} from '$lib/types_ingest';

/** Waits before the second and third attempt of one request to the bucket. */
export const RETRY_WAIT_MS = [500, 1_500] as const;

const REQUEST_BASE_TIMEOUT_MS = 30_000;
/** The slowest link a request is still expected to finish on; the time limit grows with the size. */
const REQUEST_MIN_BYTES_PER_SECOND = 128 * 1024;

/** The time limit of one request to the bucket that carries `bytes`. */
export function uploadTimeoutMs(bytes: number): number {
  return (
    REQUEST_BASE_TIMEOUT_MS + Math.ceil(bytes / REQUEST_MIN_BYTES_PER_SECOND) * 1_000
  );
}

// A browser reports a blocked cross-origin request only as a bare network `TypeError`, so these
// sentences are the client's own; a text the bucket sends is shown as it came.
const CORS_REFUSED = 'the storage bucket refused the upload (CORS)';
const TIMED_OUT = 'the storage bucket did not answer in time';
const NO_ETAG =
  'the storage bucket did not expose the part ETag (its CORS rule must expose the ETag header)';
const UPLOAD_FAILED_KIND = 'upload_failed';
const EMPTY_FILE_TYPE = 'application/octet-stream';

/** A request to the bucket that failed for good: the file is a failed result, the run goes on. */
class UploadFailure extends Error {}

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const id = setTimeout(resolve, ms);
    signal.addEventListener(
      'abort',
      () => {
        clearTimeout(id);
        reject(signal.reason);
      },
      { once: true },
    );
  });
}

/** The bucket's own sentence (S3 answers an XML `Message`), else a plain one with the status. */
async function storageText(res: Response): Promise<string> {
  const body = await res.text().catch(() => '');
  const message = /<Message>([^<]*)<\/Message>/.exec(body)?.[1];
  return message || `the storage bucket answered ${res.status}`;
}

/** One request with its own time limit; a failure is an `UploadFailure`, a run abort propagates. */
async function attempt(
  send: (signal: AbortSignal) => Promise<Response>,
  bytes: number,
  run: AbortSignal,
): Promise<Response> {
  const limit = new AbortController();
  const timer = setTimeout(() => limit.abort(), uploadTimeoutMs(bytes));
  try {
    const res = await send(AbortSignal.any([run, limit.signal]));
    if (!res.ok) throw new UploadFailure(await storageText(res));
    return res;
  } catch (e) {
    run.throwIfAborted();
    if (e instanceof UploadFailure) throw e;
    if (limit.signal.aborted) throw new UploadFailure(TIMED_OUT);
    throw new UploadFailure(e instanceof TypeError ? CORS_REFUSED : String(e));
  } finally {
    clearTimeout(timer);
  }
}

/** A request tried at most three times, with the bounded waits of `RETRY_WAIT_MS` between. */
async function sendWithRetry(
  send: (signal: AbortSignal) => Promise<Response>,
  bytes: number,
  run: AbortSignal,
): Promise<Response> {
  for (let tried = 0; ; tried++) {
    try {
      return await attempt(send, bytes, run);
    } catch (e) {
      if (!(e instanceof UploadFailure) || tried >= RETRY_WAIT_MS.length) throw e;
      await sleep(RETRY_WAIT_MS[tried]!, run);
    }
  }
}

async function sendPost(
  file: File,
  target: DirectUploadPostFile,
  run: AbortSignal,
): Promise<DirectUploadFinishFile> {
  const form = new FormData();
  for (const [name, value] of Object.entries(target.post.fields))
    form.append(name, value);
  form.append('file', file, file.name); // S3 reads the file field last
  await sendWithRetry(
    (signal) => fetch(target.post.url, { method: 'POST', body: form, signal }),
    file.size,
    run,
  );
  return { index: target.index, name: file.name, multipart_id: null, parts: null };
}

async function sendParts(
  file: File,
  target: DirectUploadMultipartFile,
  run: AbortSignal,
): Promise<DirectUploadFinishFile> {
  const parts: { number: number; etag: string }[] = [];
  for (const part of target.parts) {
    const start = (part.number - 1) * target.part_size;
    const body = file.slice(start, Math.min(file.size, start + target.part_size));
    const res = await sendWithRetry(
      (signal) => fetch(part.url, { method: 'PUT', body, signal }),
      body.size,
      run,
    );
    const etag = res.headers.get('ETag');
    if (!etag) throw new UploadFailure(NO_ETAG);
    parts.push({ number: part.number, etag });
  }
  return {
    index: target.index,
    name: file.name,
    multipart_id: target.multipart_id,
    parts,
  };
}

function sendFile(
  file: File,
  target: DirectUploadSignResponse['files'][number],
  run: AbortSignal,
): Promise<DirectUploadFinishFile> {
  return 'post' in target ? sendPost(file, target, run) : sendParts(file, target, run);
}

const EMPTY_SUMMARY: BatchIngestSummary = {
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

function failedResult(
  name: string,
  identifier: string,
  error: string,
  kind: string,
): IngestImageResult {
  return {
    status: 'failed',
    image_id: '',
    image_path: name,
    imohash: '',
    n_crops: 0,
    n_regions: 0,
    error,
    error_kind: kind,
    source_identifier: identifier,
    n_embedded: 0,
    n_not_embedded: 0,
    n_embed_failed: 0,
    n_filtered: 0,
    detector_errors: [],
  };
}

/** The object key inside a result's `s3://bucket/key#etag=...` reference. */
function keyOfReference(reference: string | null): string | null {
  const key = /^s3:\/\/[^/]+\/([^#]*)/.exec(reference ?? '')?.[1];
  return key === undefined ? null : decodeURIComponent(key);
}

/**
 * The finish answer in the shape of today's upload answer. The run controller pairs a result with
 * its file by the identifier it sent; the finish answer names an object, so each result is paired
 * through the key the sign answer gave that file.
 */
function combine(
  req: IngestUploadRequest,
  sign: DirectUploadSignResponse,
  ingest: BatchIngestResponse | null,
  rejected: DirectUploadRejected[],
  unsent: Map<number, string>,
): BatchIngestResponse {
  const indexOfKey = new Map(sign.files.map((f) => [f.key, f.index]));
  const results = (ingest?.results ?? []).map((r) => {
    const index = indexOfKey.get(keyOfReference(r.source_identifier) ?? '');
    return index === undefined
      ? r
      : { ...r, source_identifier: req.identifiers[index] ?? r.source_identifier };
  });
  for (const r of rejected) {
    results.push(
      failedResult(r.name, req.identifiers[r.index] ?? r.name, r.error, r.error),
    );
  }
  for (const [index, error] of unsent) {
    const name = req.files[index]?.name ?? '';
    results.push(
      failedResult(name, req.identifiers[index] ?? name, error, UPLOAD_FAILED_KIND),
    );
  }
  const refused = rejected.length + unsent.size;
  const base = ingest?.summary ?? EMPTY_SUMMARY;
  const status = refused === 0 && ingest ? ingest.status : ingest ? 'partial' : 'error';
  return { status, summary: { ...base, failed: base.failed + refused }, results };
}

/**
 * Sign the chunk, send each file to the bucket, then finish. A file that cannot be sent is a
 * failed result with the bucket's text; a run abort stops at once and rejects with its reason.
 *
 * @throws the run's abort reason, or the `ApiError` of the sign or finish call.
 */
export async function directUpload(
  req: IngestUploadRequest,
  signal: AbortSignal = new AbortController().signal,
): Promise<BatchIngestResponse> {
  const sign = await signDirectUpload(
    {
      files: req.files.map((f) => ({
        name: f.name,
        size: f.size,
        content_type: f.type || EMPTY_FILE_TYPE,
      })),
    },
    signal,
  );
  const sent: DirectUploadFinishFile[] = [];
  const unsent = new Map<number, string>();
  for (const target of sign.files) {
    const file = req.files[target.index];
    if (!file)
      throw new Error(`the sign answer names file ${target.index}, which was not sent`);
    try {
      sent.push(await sendFile(file, target, signal));
    } catch (e) {
      if (!(e instanceof UploadFailure)) throw e;
      unsent.set(target.index, e.message);
    }
  }
  const finish =
    sent.length > 0
      ? await finishDirectUpload(sign.upload_id, { files: sent }, signal)
      : null;
  return combine(req, sign, finish?.ingest ?? null, finish?.rejected ?? [], unsent);
}
