/**
 * AboutStore: the served facts of the running build (`GET {API_PREFIX}/about`), read once and
 * kept for the page's lifetime. A build does not change under an open page, so the About dialog,
 * the sign-in page and Settings, System status share one read. A failed read is not kept, so the
 * next `ensure()` asks again.
 */
import { getAbout } from '$lib/api_about';
import { apiErrorText } from '$lib/api_errors';
import type { AboutInfo } from '$contracts/ts/libraryWire';

class AboutStore {
  info = $state.raw<AboutInfo | null>(null);
  error = $state<string | null>(null);
  #pending: Promise<void> | null = null;

  /** Loads the facts unless they are loaded or loading. */
  ensure(): Promise<void> {
    if (this.info) return Promise.resolve();
    this.#pending ??= this.#read().finally(() => (this.#pending = null));
    return this.#pending;
  }

  async #read(): Promise<void> {
    this.error = null;
    try {
      this.info = await getAbout();
    } catch (e) {
      this.error = apiErrorText(e);
    }
  }

  /** For tests: forget what was read. */
  reset(): void {
    this.info = null;
    this.error = null;
    this.#pending = null;
  }
}

export const aboutStore = new AboutStore();
