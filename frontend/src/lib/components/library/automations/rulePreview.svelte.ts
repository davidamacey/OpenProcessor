/**
 * The server's count of the photos a rule would act on now, read a moment after the person stops
 * editing. `watch` takes the draft's request body (or null while the draft is incomplete) and
 * replaces any read still waiting or running.
 */
import type { Automation, AutomationPreview } from '$contracts/ts/libraryWire';
import { apiErrorText } from '$lib/api_errors';
import { previewAutomation } from '$lib/api_libraryTidy';

const DELAY_MS = 400;

export class RulePreview {
  result = $state.raw<AutomationPreview | null>(null);
  error = $state<string | null>(null);
  busy = $state(false);

  #timer: ReturnType<typeof setTimeout> | undefined;
  #ctrl: AbortController | null = null;

  watch(ruleId: string, body: Automation | null): void {
    this.stop();
    if (body === null) {
      this.result = null;
      this.error = null;
      return;
    }
    this.busy = true;
    this.#timer = setTimeout(() => void this.#read(ruleId, body), DELAY_MS);
  }

  stop(): void {
    clearTimeout(this.#timer);
    this.#ctrl?.abort();
    this.#ctrl = null;
  }

  async #read(ruleId: string, body: Automation): Promise<void> {
    const ctrl = new AbortController();
    this.#ctrl = ctrl;
    try {
      const got = await previewAutomation(ruleId, body, ctrl.signal);
      this.result = got;
      this.error = null;
    } catch (e) {
      if (ctrl.signal.aborted) return;
      this.result = null;
      this.error = apiErrorText(e);
    }
    this.busy = false;
  }
}
