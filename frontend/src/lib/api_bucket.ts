/**
 * The two calls Cropwright makes to the storage bucket itself, not to the API: a presigned POST
 * form and a presigned PUT of one multipart part. The URLs and fields come from the API's sign
 * answer (`POST {prefix}/uploads/direct`); the bucket, not the API, answers them, so they carry no
 * project prefix. Retries, time limits and the meaning of a refusal stay with the caller
 * (`$lib/ingest/directUpload`).
 */

export function postToBucket(
  url: string,
  form: FormData,
  signal: AbortSignal,
): Promise<Response> {
  return fetch(url, { method: 'POST', body: form, signal });
}

export function putPartToBucket(
  url: string,
  body: Blob,
  signal: AbortSignal,
): Promise<Response> {
  return fetch(url, { method: 'PUT', body, signal });
}
