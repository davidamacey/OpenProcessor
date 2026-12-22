/**
 * The two calls Cropwright makes to the storage bucket itself, not to the API: a presigned POST
 * form and a presigned PUT of one multipart part. The URLs and fields come from the API's sign
 * answer (`POST {prefix}/uploads/direct`); the bucket, not the API, answers them, so they carry no
 * project prefix. Retries, time limits and the meaning of a refusal stay with the caller
 * (`$lib/ingest/directUpload`).
 */

import { fetchWithProgress, type UploadProgress } from '$lib/api_xhr';

function send(
  url: string,
  init: RequestInit,
  onProgress: UploadProgress | undefined,
): Promise<Response> {
  return onProgress ? fetchWithProgress(url, init, onProgress) : fetch(url, init);
}

export function postToBucket(
  url: string,
  form: FormData,
  signal: AbortSignal,
  onProgress?: UploadProgress,
): Promise<Response> {
  return send(url, { method: 'POST', body: form, signal }, onProgress);
}

export function putPartToBucket(
  url: string,
  body: Blob,
  signal: AbortSignal,
  onProgress?: UploadProgress,
): Promise<Response> {
  return send(url, { method: 'PUT', body, signal }, onProgress);
}
