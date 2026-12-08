/**
 * The served words of the exclusion screens: the label and sentence of each level and kind of
 * subject, and the label of each kind of evidence and sweep result, as `GET {L}/exclusions`
 * serves them in `options`. The rules list keeps the answer it read; a screen away from that list
 * (a photo's "excluded" banner, the candidates review) asks for it once. Until the words arrive a
 * code stands for itself. Only the tone of a level's chip is chosen here: it helps the eye, the
 * served words carry the meaning.
 */
import type { ExclusionOptions } from '$contracts/ts/libraryWire';
import { getExclusions } from '$lib/api_libraryExclusions';

/** The wire codes the rule form branches on (its fields differ by kind); pinned to the contract
 *  by `exclusionWords.test.ts`. Their words are served. */
export const LEVEL_CODES = ['show_less', 'block', 'hide'] as const;
export const SUBJECT_KIND_CODES = [
  'person',
  'class',
  'text',
  'date_range',
  'annual_date',
  'place',
  'album',
] as const;
export type Level = (typeof LEVEL_CODES)[number];
export type SubjectKind = (typeof SUBJECT_KIND_CODES)[number];
type Tone = 'info' | 'warn' | 'danger' | 'neutral';

const LEVEL_TONES: Record<Level, Tone> = {
  show_less: 'info',
  block: 'warn',
  hide: 'danger',
};

class ExclusionWords {
  options = $state<ExclusionOptions | null>(null);
  #reading: Promise<void> | null = null;

  /** Keep the words of an answer of `GET {L}/exclusions` already read. */
  keep(options: ExclusionOptions): void {
    this.options = options;
  }

  /** Read the words once, for a screen that shows a level or a kind without the rules list. */
  ensure(): Promise<void> {
    if (this.options) return Promise.resolve();
    this.#reading ??= getExclusions().then(
      (answer) => this.keep(answer.options),
      () => {
        // a failed read leaves the codes on screen and lets the next screen try again
        this.#reading = null;
      },
    );
    return this.#reading;
  }

  get levels(): ExclusionOptions['levels'] {
    return this.options?.levels ?? [];
  }

  get kinds(): ExclusionOptions['subject_kinds'] {
    return this.options?.subject_kinds ?? [];
  }

  level(code: string): string {
    return this.levels.find((w) => w.value === code)?.label ?? code;
  }

  levelHelp(code: string): string {
    return this.levels.find((w) => w.value === code)?.help ?? '';
  }

  kind(code: string): string {
    return this.kinds.find((w) => w.value === code)?.label ?? code;
  }

  kindHelp(code: string): string {
    return this.kinds.find((w) => w.value === code)?.help ?? '';
  }

  evidence(code: string): string {
    return this.options?.evidence.find((w) => w.value === code)?.label ?? code;
  }

  evidenceHelp(code: string): string {
    return this.options?.evidence.find((w) => w.value === code)?.help ?? '';
  }

  sweepState(code: string): string {
    return this.options?.sweep_states.find((w) => w.value === code)?.label ?? code;
  }
}

export const exclusionWords = new ExclusionWords();

/** The tone of a level's chip. */
export function levelTone(level: string): Tone {
  return LEVEL_TONES[level as Level] ?? 'neutral';
}
