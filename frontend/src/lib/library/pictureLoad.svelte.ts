/**
 * Why a served picture did not show, and when to ask again. An `<img>` error event carries no
 * status or body (MDN, HTMLImageElement `error` event), so the failed URL is asked once more
 * with `fetch` to read the typed error the backend serves (`{detail: {error, message}}`).
 * The words are the backend's; only a server that cannot be reached at all is worded here.
 * A busy image engine or database (`image_engine_busy`, `database_busy`, 503) is retried after its `Retry-After` seconds
 * (MDN, Retry-After header), at most `AUTO_RETRIES` times; every other failure waits for Retry.
 */
import { probePicture } from '$lib/api_images';
import { apiErrorText, ApiError, structuredErrorCode } from '$lib/api_errors';

/** Automatic retries of a busy server before the person is left with the Retry button. */
export const AUTO_RETRIES = 3;
/** The answers that ask for the same picture again after `Retry-After`. */
const BUSY_CODES = new Set(['image_engine_busy', 'database_busy']);
/** The longest a served `Retry-After` is honoured (seconds). */
const MAX_WAIT_S = 10;
const DEFAULT_WAIT_S = 5;
const UNREACHABLE = 'The picture could not be reached. Check the connection and retry.';
const UNSHOWN = 'The picture could not be shown.';

export interface PictureFailure {
  /** The served `detail.error` code, when the body carried one. */
  code: string | null;
  message: string;
}

export class PictureLoad {
  /** Bumped for each reload: the caller keys its `<img>` on it. */
  attempt = $state(0);
  failure = $state<PictureFailure | null>(null);
  #auto = 0;
  #timer: ReturnType<typeof setTimeout> | null = null;

  /** The `<img>` of `url` fired `error`: read why, then reload or show the message. */
  async failed(url: string): Promise<void> {
    this.#clear();
    let res: Response;
    try {
      res = await probePicture(url);
    } catch {
      this.failure = { code: null, message: UNREACHABLE };
      return;
    }
    if (res.ok) {
      // Served by now: the failure was a moment's. Reload, but a picture that keeps failing to
      // decode ends in the message, not a loop.
      if (this.#auto < AUTO_RETRIES) {
        this.#auto += 1;
        this.#reload();
      } else {
        this.failure = { code: null, message: UNSHOWN };
      }
      return;
    }
    const body = await res.json().catch(() => null);
    const code = structuredErrorCode(body) ?? (body?.code as string | undefined) ?? null;
    const message = apiErrorText(new ApiError(res.status, url, body));
    this.failure = { code, message };
    if (code !== null && BUSY_CODES.has(code) && this.#auto < AUTO_RETRIES) {
      this.#auto += 1;
      this.#timer = setTimeout(() => this.#reload(), waitMs(res));
    }
  }

  /** The person's Retry: ask again now, with a fresh automatic budget. */
  retry(): void {
    this.#clear();
    this.#auto = 0;
    this.#reload();
  }

  /** A new photo: no failure, no pending retry. */
  reset(): void {
    this.#clear();
    this.#auto = 0;
    this.failure = null;
  }

  #reload(): void {
    this.failure = null;
    this.attempt += 1;
  }

  #clear(): void {
    if (this.#timer) clearTimeout(this.#timer);
    this.#timer = null;
  }
}

function waitMs(res: Response): number {
  const secs = Number(res.headers.get('Retry-After'));
  const wait = Number.isFinite(secs) && secs > 0 ? secs : DEFAULT_WAIT_S;
  return Math.min(wait, MAX_WAIT_S) * 1000;
}
