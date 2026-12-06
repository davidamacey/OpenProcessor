/**
 * One phone pairing seen from the signed-in computer (`docs/design/phone_approve_connect_plan.md`).
 *
 * `begin()` asks the server for a pairing (the step-up dialog opens first when the person's proof
 * has lapsed) and keeps its one-time `code` for the QR code. The controller then reads the pairing
 * every served `poll_after_s`, the way `$lib/promoteJobController` does, until it ends. `waiting`
 * means a phone scanned the code and named itself: `approve()` or `deny()` is the person's verdict.
 * After approval the phone collects its key, which the pairing shows as `connected`.
 */
import { ApiError, apiErrorText } from '$lib/api_errors';
import { StepUpCancelled, stepUp } from '$lib/components/account/stepUp.svelte';
import {
  decidePhonePairing,
  getPhonePairing,
  startPhonePairing,
} from '$lib/api_libraryPhones';
import type { PhonePairing, PhonePairingStarted } from '$contracts/ts/libraryWire';

const MAX_POLL_FAILURES = 5;
/** Never poll faster than this, whatever is served. */
const MIN_POLL_S = 1;

export type PairingPhase =
  | 'idle'
  | 'starting'
  | 'open'
  | 'waiting'
  | 'approved'
  | 'connected'
  | 'denied'
  | 'expired'
  /** The person closed the sign-in prompt, or the pairing could not be made: the QR code works without it. */
  | 'unavailable';

const ENDED: readonly PairingPhase[] = ['connected', 'denied', 'expired', 'unavailable'];

export interface PairingDeps {
  start: typeof startPhonePairing;
  read: typeof getPhonePairing;
  decide: typeof decidePhonePairing;
  now: () => number;
}

export class PhonePairingController {
  phase = $state<PairingPhase>('idle');
  /** The one-time code for the QR code; shown once, never stored. */
  code = $state<string | null>(null);
  /** The phone that claimed the pairing. */
  deviceName = $state<string | null>(null);
  platform = $state<string | null>(null);
  /** A served sentence for the last failed read or verdict. */
  error = $state<string | null>(null);
  /** A verdict is on its way. */
  deciding = $state<'approve' | 'deny' | null>(null);

  #deps: PairingDeps;
  #id: string | null = null;
  #expiresAt = 0;
  #timer: ReturnType<typeof setTimeout> | null = null;
  #abort: AbortController | null = null;
  #failures = 0;
  #gen = 0;

  constructor(deps: Partial<PairingDeps> = {}) {
    this.#deps = {
      start: startPhonePairing,
      read: getPhonePairing,
      decide: decidePhonePairing,
      now: Date.now,
      ...deps,
    };
  }

  get ended(): boolean {
    return ENDED.includes(this.phase);
  }

  /** Make the pairing for `project` and start reading it. A person who closes the step-up prompt, or a refusal, leaves `unavailable`. */
  async begin(project: string): Promise<void> {
    this.stop();
    const gen = ++this.#gen;
    this.phase = 'starting';
    this.error = null;
    this.code = null;
    this.deviceName = null;
    this.platform = null;
    let started: PhonePairingStarted;
    try {
      started = await stepUp.run(() => this.#deps.start(project));
    } catch (e) {
      if (gen !== this.#gen) return;
      if (!(e instanceof StepUpCancelled)) this.error = apiErrorText(e);
      this.phase = 'unavailable';
      return;
    }
    if (gen !== this.#gen) return;
    this.#id = started.pairing_id;
    this.code = started.code;
    this.#apply(started, gen);
  }

  /** The person's verdict on the waiting phone. A lapsed proof opens the step-up prompt first. */
  async decide(verdict: 'approve' | 'deny'): Promise<void> {
    const id = this.#id;
    if (!id || this.deciding || this.phase !== 'waiting') return;
    const gen = this.#gen;
    this.deciding = verdict;
    this.error = null;
    try {
      const view = await stepUp.run(() => this.#deps.decide(id, verdict));
      if (gen === this.#gen) this.#apply(view, gen);
    } catch (e) {
      if (gen !== this.#gen) return;
      if (!(e instanceof StepUpCancelled)) {
        this.error = apiErrorText(e);
        // 409: the phone request moved on (expired, or answered elsewhere); show where it stands.
        if (e instanceof ApiError && e.status === 409) void this.#read(id, gen);
      }
    } finally {
      if (gen === this.#gen) this.deciding = null;
    }
  }

  stop(): void {
    this.#gen++;
    this.#clearTimer();
    this.#abort?.abort();
    this.#abort = null;
    this.deciding = null;
  }

  #clearTimer(): void {
    if (this.#timer) clearTimeout(this.#timer);
    this.#timer = null;
  }

  #apply(view: PhonePairing, gen: number): void {
    this.#failures = 0;
    this.#expiresAt = Date.parse(view.expires_at);
    this.deviceName = view.device_name;
    this.platform = view.platform;
    this.phase = view.state as PairingPhase;
    if (this.ended) {
      this.#clearTimer();
      return;
    }
    this.#schedule(view.poll_after_s, gen);
  }

  #schedule(pollAfterS: number, gen: number): void {
    this.#clearTimer();
    const id = this.#id;
    if (!id) return;
    const wait = Math.max(MIN_POLL_S, pollAfterS) * 1000;
    this.#timer = setTimeout(() => void this.#read(id, gen), wait);
  }

  async #read(id: string, gen: number): Promise<void> {
    if (gen !== this.#gen) return;
    // The code stops working at `expires_at`; the screen says so without waiting for the server's word.
    if (this.#deps.now() >= this.#expiresAt && this.phase !== 'approved') {
      this.#clearTimer();
      this.phase = 'expired';
      return;
    }
    this.#abort?.abort();
    const abort = (this.#abort = new AbortController());
    try {
      const view = await this.#deps.read(id, abort.signal);
      if (gen === this.#gen) this.#apply(view, gen);
    } catch (e) {
      if (gen !== this.#gen) return;
      this.#failures++;
      const gone = e instanceof ApiError && e.status === 404;
      if (gone || this.#failures >= MAX_POLL_FAILURES) {
        this.error = apiErrorText(e);
        this.phase = 'unavailable';
        return;
      }
      this.#schedule(MIN_POLL_S * 3, gen);
    }
  }
}
