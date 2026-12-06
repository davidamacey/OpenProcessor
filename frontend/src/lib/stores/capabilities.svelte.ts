/**
 * CapabilitiesStore: the served capability document (`GET {API_PREFIX}/system/capabilities`),
 * read once per session. Which features this deployment leaves off, and the sentence for each, are
 * the server's: the screens hide the entry points of a feature that is off and the System page lists
 * them with that sentence. While the document is not read, or when the read fails, nothing is hidden
 * (the server refuses a call to a feature that is off with the same sentence), so an API that is
 * down never strips the app. A failed read is not kept, so the next `ensure()` asks again.
 */
import { apiErrorText } from '$lib/api_errors';
import { getCapabilities } from '$lib/api_capabilities';
import type { CapabilityFeature, SystemCapabilities } from '$contracts/ts/libraryWire';

class CapabilitiesStore {
  doc = $state.raw<SystemCapabilities | null>(null);
  error = $state<string | null>(null);
  #pending: Promise<void> | null = null;

  /** Loads the document unless it is loaded or loading. */
  ensure(): Promise<void> {
    if (this.doc) return Promise.resolve();
    this.#pending ??= this.#read().finally(() => (this.#pending = null));
    return this.#pending;
  }

  async #read(): Promise<void> {
    this.error = null;
    try {
      this.doc = await getCapabilities();
    } catch (e) {
      this.error = apiErrorText(e);
    }
  }

  /** The row of `name`, or `null` before the document is read. */
  feature(name: string): CapabilityFeature | null {
    return this.doc?.features.find((f) => f.name === name) ?? null;
  }

  /** Whether `name` is known to be off; `false` while the document is unread. */
  off(name: string): boolean {
    return this.feature(name)?.available === false;
  }

  /** The sentence that says why `name` is off, or `null` when it is on or unknown. */
  whyOff(name: string): string | null {
    const row = this.feature(name);
    return row && !row.available ? row.words : null;
  }

  /** For tests: forget what was read. */
  reset(): void {
    this.doc = null;
    this.error = null;
    this.#pending = null;
  }
}

export const capabilitiesStore = new CapabilitiesStore();
