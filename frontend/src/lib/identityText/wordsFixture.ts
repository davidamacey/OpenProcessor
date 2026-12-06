/** A served `IdentityTextWords` for the tests. Its sentences differ from the real answer's on
 *  purpose: a screen must show what it is served, not a word of its own. */
import type { IdentityTextWords } from '$contracts/ts/libraryWire';

export const WORDS_FIXTURE: IdentityTextWords = {
  modes: {
    off: { label: 'Do not keep text', help: 'Nothing is read.' },
    raw: { label: 'Keep the text', help: 'Text is read and stored as written.' },
  },
  matches: {
    exact: { label: 'Exact', help: 'The whole text is the same.' },
    fuzzy: { label: 'Close', help: 'One or two characters off.' },
    fragment: { label: 'Contains', help: 'The text has what you typed.' },
  },
  tiers: {
    confident: { label: 'Sure', help: 'Every character is certain.' },
    partial: { label: 'Partly sure', help: 'Some characters are uncertain.' },
    none: { label: 'No reading', help: 'Nothing could be read.' },
  },
  agreements: {
    agree: { label: 'Both agree', help: 'Two readers read the same text.' },
    disagree: { label: 'They differ', help: 'The readers read different text.' },
    single: { label: 'One reader', help: 'Only one reader read it.' },
  },
  off_sentence: 'Text on objects is switched off',
  no_photos_sentence: 'Nothing has this text.',
};
