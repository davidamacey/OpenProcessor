/**
 * The words of text on an object. The server serves ids (a mode, a match kind) and no label, so
 * the words for the ids the contract names sit here, in one place; an id this build does not
 * know is shown as its humanised id, never hidden.
 */
import { humanizeId } from '$lib/humanizeId';
import type { TextMatch } from '$lib/types_itemFilter';

export interface IdWords {
  label: string;
  help: string;
}

const MODE_WORDS: Record<string, IdWords> = {
  off: {
    label: 'Off',
    help: 'No text is read, stored, shown, searched or exported.',
  },
  raw: {
    label: 'Store the text',
    help: 'Text is read and stored as written. It can be shown, searched and grouped.',
  },
};

const MATCH_WORDS: Record<TextMatch, IdWords> = {
  exact: { label: 'Exact', help: 'The whole text is the same.' },
  fuzzy: {
    label: 'Close',
    help: 'The text is nearly the same, one or two characters off.',
  },
  fragment: { label: 'Part of the text', help: 'The text contains what you typed.' },
};

/** The words of a privacy mode id. */
export function modeWords(mode: string): IdWords {
  return MODE_WORDS[mode] ?? { label: humanizeId(mode), help: '' };
}

/** The words of a search match kind. */
export function matchWords(match: TextMatch): IdWords {
  return MATCH_WORDS[match];
}
