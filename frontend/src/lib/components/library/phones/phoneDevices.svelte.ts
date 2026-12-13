/**
 * The Phones page's list: the first page, the pages after it, and the live refresh. A phone's counts,
 * last seen and last error change while the page is open, so the first page is read again on a
 * `library.changed` frame (a backup landed photos), on a job frame of a phone upload being processed on
 * the server, when the tab becomes visible and on a slow poll while it is. A refresh that fails leaves the rows on screen and says so; it never empties them.
 */
import type { PhoneDevice, PhoneDevices } from '$contracts/ts/libraryWire';
import { getPhoneDevices } from '$lib/api_libraryPhones';
import { onLibraryChanged } from '$lib/library/libraryChanges';
import { subscribeCurationEvents } from '$lib/sse';

/** The job kind the server runs for each accepted phone upload. */
const UPLOAD_JOB_KIND = 'phone_upload_process';

const POLL_MS = 15_000;
/** A burst of frames is answered by one read this long after the last. */
const FRAME_DELAY_MS = 1_000;

interface Deps {
  read?: typeof getPhoneDevices;
  pollMs?: number;
  subscribe?: typeof subscribeCurationEvents;
}

export class PhoneDevicesController {
  page = $state.raw<PhoneDevices | null>(null);
  devices = $state.raw<PhoneDevice[]>([]);
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  error = $state<unknown>(null);
  moreBusy = $state(false);
  /** The last page read failed; shown at the foot of the list with a Retry. */
  moreError = $state<unknown>(null);
  /** The last refresh failed: the rows shown may be behind the server. */
  refreshError = $state<unknown>(null);

  readonly #read: typeof getPhoneDevices;
  readonly #pollMs: number;
  readonly #subscribe: typeof subscribeCurationEvents;
  readonly #ctrl = new AbortController();
  /** How many rows the first page held, so a refresh keeps only the pages read after it. */
  #firstPage = 0;
  #refreshing = false;
  #frameTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(deps: Deps = {}) {
    this.#read = deps.read ?? getPhoneDevices;
    this.#pollMs = deps.pollMs ?? POLL_MS;
    this.#subscribe = deps.subscribe ?? subscribeCurationEvents;
  }

  async load(): Promise<void> {
    this.status = 'loading';
    try {
      const next = await this.#read(null, this.#ctrl.signal);
      this.page = next;
      this.devices = next.devices;
      this.#firstPage = next.devices.length;
      this.refreshError = null;
      this.status = 'ready';
    } catch (e) {
      if (this.#ctrl.signal.aborted) return;
      this.error = e;
      this.status = 'failed';
    }
  }

  async more(): Promise<void> {
    if (this.moreBusy) return;
    this.moreBusy = true;
    this.moreError = null;
    try {
      const next = await this.#read(this.page?.next_cursor ?? null, this.#ctrl.signal);
      this.page = next;
      this.devices = [...this.devices, ...next.devices];
    } catch (e) {
      if (!this.#ctrl.signal.aborted) this.moreError = e;
    } finally {
      this.moreBusy = false;
    }
  }

  /** Reads the first page again and puts it in place of the first rows; the pages read after it stay. */
  async refresh(): Promise<void> {
    if (this.#refreshing || this.status !== 'ready') return;
    this.#refreshing = true;
    try {
      const fresh = await this.#read(null, this.#ctrl.signal);
      const tail = this.devices.slice(this.#firstPage);
      const keepTail = tail.length > 0;
      // eslint-disable-next-line svelte/prefer-svelte-reactivity -- local, consumed within this call
      const seen = new Set(fresh.devices.map((d) => d.device_id));
      this.devices = keepTail
        ? [...fresh.devices, ...tail.filter((d) => !seen.has(d.device_id))]
        : fresh.devices;
      this.page = keepTail ? { ...fresh, next_cursor: this.page!.next_cursor } : fresh;
      this.#firstPage = fresh.devices.length;
      this.refreshError = null;
    } catch (e) {
      if (!this.#ctrl.signal.aborted) this.refreshError = e;
    } finally {
      this.#refreshing = false;
    }
  }

  /** A phone was forgotten: its row leaves at once. */
  removed(device: PhoneDevice): void {
    this.devices = this.devices.filter((d) => d.device_id !== device.device_id);
    this.#firstPage = Math.max(0, this.#firstPage - 1);
  }

  /** A burst of frames is answered by one read, `FRAME_DELAY_MS` after the last. */
  #refreshSoon(): void {
    if (this.#frameTimer) clearTimeout(this.#frameTimer);
    this.#frameTimer = setTimeout(() => {
      this.#frameTimer = null;
      void this.refresh();
    }, FRAME_DELAY_MS);
  }

  /** Follows the server while the page is open; the returned function stops it. */
  start(): () => void {
    const off = onLibraryChanged(() => this.#refreshSoon());
    // A job frame carries no topic; the kind says whether it is an upload being processed.
    const jobs = this.#subscribe({
      types: ['job.state', 'job.progress'],
      onEvent: (event) => {
        if ((event as { kind?: unknown }).kind === UPLOAD_JOB_KIND) this.#refreshSoon();
      },
      onResync: () => this.#refreshSoon(),
    });
    const onVisible = () => {
      if (document.visibilityState === 'visible') this.#refreshSoon();
    };
    document.addEventListener('visibilitychange', onVisible);
    const poll = setInterval(() => {
      if (document.visibilityState === 'visible') void this.refresh();
    }, this.#pollMs);
    return () => {
      off();
      jobs.close();
      document.removeEventListener('visibilitychange', onVisible);
      clearInterval(poll);
      if (this.#frameTimer) clearTimeout(this.#frameTimer);
      this.#frameTimer = null;
    };
  }

  dispose(): void {
    this.#ctrl.abort();
  }
}
