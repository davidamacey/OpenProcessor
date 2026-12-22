/**
 * `fetch` with upload progress. The Fetch API reports none for a request body;
 * `XMLHttpRequest.upload` does
 * (https://developer.mozilla.org/en-US/docs/Web/API/XMLHttpRequest/upload). It answers a real
 * `Response` and rejects as `fetch` does (`TypeError` for a network failure, the signal's reason
 * for an abort), so a caller reads both the same way.
 */

/** How much of the request body has been sent, from 0 to 1. */
export type UploadProgress = (fraction: number) => void;

/** Statuses a `Response` may not carry a body for (Fetch, "null body status"). */
const NULL_BODY_STATUS: ReadonlySet<number> = new Set([204, 205, 304]);

/** `getAllResponseHeaders()` is one `name: value` line per header. */
function responseHeaders(xhr: XMLHttpRequest): Headers {
  const headers = new Headers();
  for (const line of xhr.getAllResponseHeaders().split('\r\n')) {
    const colon = line.indexOf(':');
    if (colon > 0)
      headers.append(line.slice(0, colon).trim(), line.slice(colon + 1).trim());
  }
  return headers;
}

export function fetchWithProgress(
  url: string,
  init: RequestInit,
  onProgress: UploadProgress,
): Promise<Response> {
  return new Promise((resolve, reject) => {
    const signal = init.signal;
    if (signal?.aborted) {
      reject(signal.reason);
      return;
    }
    const xhr = new XMLHttpRequest();
    xhr.open(init.method ?? 'GET', url);
    new Headers(init.headers).forEach((value, name) => xhr.setRequestHeader(name, value));
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && e.total > 0) onProgress(e.loaded / e.total);
    };
    const stop = () => xhr.abort();
    signal?.addEventListener('abort', stop, { once: true });
    const settled = () => signal?.removeEventListener('abort', stop);
    xhr.onload = () => {
      settled();
      resolve(
        new Response(NULL_BODY_STATUS.has(xhr.status) ? null : xhr.responseText, {
          status: xhr.status,
          headers: responseHeaders(xhr),
        }),
      );
    };
    xhr.onerror = () => {
      settled();
      reject(new TypeError('Failed to fetch'));
    };
    xhr.onabort = () => {
      settled();
      reject(signal?.reason ?? new DOMException('Aborted', 'AbortError'));
    };
    xhr.send((init.body ?? null) as XMLHttpRequestBodyInit | null);
  });
}
