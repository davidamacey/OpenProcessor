/**
 * The state behind the "Search model" row of the library settings: the served encoder status, the
 * choice of encoder (which re-embeds the library), the re-embed start and the refresh a poll calls
 * while a re-embed runs. It decides nothing: the options, the state words, the sentence and the
 * progress are the server's; this only says which act is offered.
 */
import type { LibraryEncoder } from '$contracts/ts/libraryWire';
import { apiErrorText, structuredDetail } from '$lib/api_errors';
import {
  chooseLibraryEncoder,
  getLibraryEncoder,
  reEmbedLibrary,
} from '$lib/api_libraryEncoder';
import { newUuid } from '$lib/uuid';

/** How often the status is read while a re-embed runs. */
export const ENCODER_POLL_MS = 5000;

export class LibraryEncoderController {
  encoder = $state.raw<LibraryEncoder | null>(null);
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  loadError = $state<unknown>(null);
  starting = $state(false);
  /** The served sentence of a refused start. */
  notice = $state<string | null>(null);
  /** An encoder picked but not confirmed yet (the switch re-embeds the whole library). */
  pending = $state<string | null>(null);
  choosing = $state(false);

  /** The re-embed is offered only when the server says a switch is needed or it failed. */
  canReEmbed = $derived(
    this.encoder?.state === 'switch_needed' || this.encoder?.state === 'failed',
  );
  reEmbedding = $derived(this.encoder?.state === 're_embedding');

  /** The first read; a failure is shown with a retry. */
  async load(signal?: AbortSignal): Promise<void> {
    this.status = 'loading';
    try {
      this.encoder = await getLibraryEncoder(signal);
      this.status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      this.loadError = e;
      this.status = 'failed';
    }
  }

  /** A poll read: a failed read keeps the last status on screen and the poll goes on. */
  async refresh(signal?: AbortSignal): Promise<void> {
    try {
      const next = await getLibraryEncoder(signal);
      if (!signal?.aborted) this.encoder = next;
    } catch {
      /* the next tick reads again */
    }
  }

  /** Pick an encoder: the library's own choice clears the pick, another one waits for confirm. */
  pick(key: string): void {
    this.notice = null;
    this.pending = key === this.encoder?.chosen_encoder ? null : key;
  }

  /** Confirm the pick: one click, one Idempotency-Key. A stale revision reads the status again so
   *  the next confirm is made against what the server holds. */
  async confirm(): Promise<void> {
    const key = this.pending;
    if (!key || !this.encoder || this.choosing) return;
    this.choosing = true;
    this.notice = null;
    try {
      this.encoder = await chooseLibraryEncoder(
        { encoder: key, expected_revision: this.encoder.revision },
        newUuid(),
      );
      this.pending = null;
    } catch (e) {
      this.notice = apiErrorText(e);
      if (structuredDetail(e)?.error === 'revision_conflict') await this.refresh();
    } finally {
      this.choosing = false;
    }
  }

  /** One click, one Idempotency-Key: a repeat of this click answers the same jobs. */
  async start(): Promise<void> {
    if (this.starting) return;
    this.starting = true;
    this.notice = null;
    try {
      this.encoder = await reEmbedLibrary(newUuid());
    } catch (e) {
      const served = apiErrorText(e);
      this.notice =
        structuredDetail(e)?.error === 'embedding_space_state'
          ? `${served} Try again shortly.`
          : served;
    } finally {
      this.starting = false;
    }
  }
}
