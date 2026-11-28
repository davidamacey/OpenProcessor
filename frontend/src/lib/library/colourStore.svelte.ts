/**
 * The colours the colour filter offers: read once from the server, with the sentence that says
 * how many photos have no colours yet. Names, labels and swatches are the server's.
 */
import type { ColourChoices } from '$contracts/ts/libraryWire';
import { getColours } from '$lib/api_libraryBrowse';
import { apiErrorText } from '$lib/api_errors';

export class ColourStore {
  status = $state<'loading' | 'ready' | 'failed'>('loading');
  choices = $state.raw<ColourChoices | null>(null);
  error = $state<string | null>(null);

  readonly #read: typeof getColours;
  #ctrl = new AbortController();

  constructor(read: typeof getColours = getColours) {
    this.#read = read;
  }

  async load(): Promise<void> {
    this.#ctrl.abort();
    const ctrl = (this.#ctrl = new AbortController());
    this.status = 'loading';
    try {
      const got = await this.#read(ctrl.signal);
      if (ctrl.signal.aborted) return;
      this.choices = got;
      this.error = null;
      this.status = 'ready';
    } catch (e) {
      if (ctrl.signal.aborted) return;
      this.error = apiErrorText(e);
      this.status = 'failed';
    }
  }

  /** The served label of a colour name, for a filter chip. */
  labelOf(name: string): string | undefined {
    return this.choices?.colours.find((c) => c.name === name)?.label;
  }

  dispose(): void {
    this.#ctrl.abort();
  }
}
