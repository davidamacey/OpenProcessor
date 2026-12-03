/**
 * One visit to a share link, as the page lives it: opening, the password step, the open link,
 * or a refusal. Every word the visitor reads about a refusal is the server's own sentence; the
 * titles only name the kind of answer (404, 410). The key of an opaque link is held in memory for
 * the one request that sends it (and a retry of that request) and dropped as soon as the server
 * has answered.
 */
import type { LinkGate, LinkView } from '$contracts/ts/libraryWire';
import { sendLinkPassword, getLinkView, openLink } from '$lib/api_sharing';
import { ApiError, apiErrorText } from '$lib/api_errors';
import { LockedCountdown } from '$lib/library/lockedCountdown.svelte';

export type Entry =
  | { kind: 'key'; key: string }
  | { kind: 'slug'; slug: string }
  | { kind: 'resume'; linkId: string };

export interface Refusal {
  status: number;
  title: string;
  text: string;
}

export type Phase = 'opening' | 'refused' | 'password' | 'open' | 'failed';

const REFUSAL_TITLE: Record<number, string> = {
  404: 'This link cannot be opened',
  410: 'This link has expired',
};

export class LinkVisit {
  phase = $state<Phase>('opening');
  linkId = $state<string | null>(null);
  view = $state.raw<LinkView | null>(null);
  refusal = $state.raw<Refusal | null>(null);
  failure = $state.raw<unknown>(null);
  /** The wrong-password or locked sentence of the password step. */
  passwordError = $state<string | null>(null);
  busy = $state(false);
  readonly lock = new LockedCountdown();

  #entry: Entry | null = null;
  readonly #onopened: (linkId: string) => void;

  constructor(onopened: (linkId: string) => void = () => undefined) {
    this.#onopened = onopened;
  }

  async start(entry: Entry): Promise<void> {
    this.#entry = entry;
    this.phase = 'opening';
    this.failure = null;
    try {
      if (entry.kind === 'resume') {
        this.linkId = entry.linkId;
        await this.#loadView(entry.linkId);
        return;
      }
      const gate = await openLink(
        entry.kind === 'key'
          ? { key: entry.key, slug: null }
          : { key: null, slug: entry.slug },
      );
      // The server has answered: the key is not needed again, and not kept.
      this.#entry = entry.kind === 'key' ? null : entry;
      await this.#afterGate(gate);
    } catch (e) {
      this.#fail(e);
    }
  }

  /** Try the last step again after a failure that may pass (a lost connection, a 5xx). */
  retry(): Promise<void> {
    return this.#entry ? this.start(this.#entry) : Promise.resolve();
  }

  async submitPassword(password: string): Promise<void> {
    if (!this.linkId || this.busy || this.lock.open) return;
    this.busy = true;
    this.passwordError = null;
    try {
      await this.#afterGate(await sendLinkPassword(this.linkId, { password }));
    } catch (e) {
      if (e instanceof ApiError && e.status === 429) {
        this.lock.set(e.retryAfterSeconds ?? 0);
      }
      if (e instanceof ApiError && (e.status === 404 || e.status === 410)) this.#fail(e);
      else this.passwordError = apiErrorText(e);
    } finally {
      this.busy = false;
    }
  }

  async #afterGate(gate: LinkGate): Promise<void> {
    this.linkId = gate.link_id;
    this.#onopened(gate.link_id);
    if (gate.needs_password) {
      this.phase = 'password';
      return;
    }
    await this.#loadView(gate.link_id);
  }

  async #loadView(linkId: string): Promise<void> {
    this.view = await getLinkView(linkId);
    this.phase = 'open';
  }

  #fail(e: unknown): void {
    if (e instanceof ApiError && (e.status === 404 || e.status === 410)) {
      this.refusal = {
        status: e.status,
        title: REFUSAL_TITLE[e.status] ?? REFUSAL_TITLE[404]!,
        text: apiErrorText(e),
      };
      this.phase = 'refused';
      this.#entry = null;
      return;
    }
    this.failure = e;
    this.phase = 'failed';
  }
}
