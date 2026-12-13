/** A served `PlateTextWords` for the tests. Its sentences differ from the real answer's on
 *  purpose: a screen must show what it is served, not a word of its own. */
import type { PlateTextWords } from '$contracts/ts/libraryWire';

export const WORDS_FIXTURE: PlateTextWords = {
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
  clearnesses: {
    typed: { label: 'Typed by you', help: 'A later reading never replaces it.' },
    both_readers: {
      label: 'Both readers match',
      help: 'Two readers read the same text.',
    },
    confident: { label: 'Clearly read', help: 'Every character is certain.' },
    partial: { label: 'Partly read', help: 'Some characters are uncertain.' },
  },
  states: {
    pending: {
      label: 'Not read in this {kind} yet',
      help: 'It is read in the background.',
    },
    none_found: { label: 'None found', help: 'Draw a box round one to add it.' },
  },
  unavailable: {
    model_not_built: {
      label: 'The plate detector is not installed on this server',
      help: 'Ask whoever runs the server.',
    },
    ceiling_off: { label: 'Reading is off for the whole server', help: '' },
  },
  controls: {
    switch: { label: 'Plate text', help: 'The plates in your photos are read and kept.' },
    corrected: { label: 'Corrected by you', help: 'A later reading never replaces it.' },
    use_reading: { label: 'Use this reading', help: '' },
    not_a_plate: { label: 'Not a plate', help: 'The reading is removed for good.' },
    add_plate: { label: 'Add a plate', help: 'Draw a box, then type what it says.' },
    to_check: { label: 'To check', help: 'The readers read these differently.' },
    turn_off: {
      label: 'Turn off and remove',
      help: 'Reading stops and the text is removed.',
    },
    remove_all: { label: 'Remove all plate text', help: 'Every stored reading goes.' },
  },
  off_sentence: 'Plate text is switched off',
  no_photos_sentence: 'Nothing has this text.',
};
