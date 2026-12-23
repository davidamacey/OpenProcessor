/** How long an upload waits by itself for a server that answers 503, and what it says meanwhile. */

import type { ApiError } from '$lib/api_errors';

const MINUTE_MS = 60_000;
/** A server that keeps saying "not yet": a reload takes about two minutes, a fresh start up to half an hour. */
const NOT_READY_LIMIT_MS = 30 * MINUTE_MS;
/** A card without room: a model in use leaves it within a minute or so, another program does not. */
const CARD_FULL_LIMIT_MS = 5 * MINUTE_MS;

const GOES_ON = 'Your upload goes on by itself.';

export const SERVER_BUSY = `The server is busy. ${GOES_ON}`;
export const ENGINE_NOT_READY = `The server's photo engine is not ready yet. ${GOES_ON}`;
const MODELS_LOADING = `The server is still getting its photo models ready. ${GOES_ON}`;
const LOAD_FAILED = `The server could not load a photo model and is trying again. ${GOES_ON}`;
const CARD_FULL = `The server's GPU has no room for a photo model right now. ${GOES_ON}`;

/** The fields of a 503's body this module reads (`engine_unavailable_response` in the API). */
interface Refusal {
  code?: unknown;
  models?: unknown;
  load_failed?: { card_full?: unknown } | null;
}

function waitWords(body: Refusal | null): string {
  if (body?.code !== 'engine_unavailable') return SERVER_BUSY;
  if (body.load_failed) return body.load_failed.card_full ? CARD_FULL : LOAD_FAILED;
  return body.models ? MODELS_LOADING : ENGINE_NOT_READY;
}

/** Go on waiting, saying `wait`; or stop and show the person `pause`. */
export type Verdict = { wait: string } | { pause: string };

export interface ServerPatience {
  /** The server refused a whole request with a 503 that names a `Retry-After`. */
  refused(e: ApiError): Verdict;
  /** The server took something, or the person said to go on: count from the start again. */
  reset(): void;
}

export function createServerPatience(): ServerPatience {
  let refusedSince: number | null = null;
  let loadFailedSince: number | null = null;

  return {
    refused(e) {
      const now = Date.now();
      const body = e.body as Refusal | null;
      const failed = body?.load_failed;
      refusedSince ??= now;
      if (failed) {
        // The first failure gets one more try: a load can lose a race with a job that is leaving the card.
        const again = loadFailedSince !== null;
        loadFailedSince ??= now;
        const spent = now - loadFailedSince >= CARD_FULL_LIMIT_MS;
        if (failed.card_full ? spent : again) {
          return { pause: e.detail ?? 'the server could not load a photo model' };
        }
      } else {
        loadFailedSince = null;
      }
      if (now - refusedSince >= NOT_READY_LIMIT_MS) {
        return { pause: e.detail ?? 'the server is still not ready' };
      }
      return { wait: waitWords(body) };
    },
    reset() {
      refusedSince = null;
      loadFailedSince = null;
    },
  };
}
