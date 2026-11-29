/**
 * Words the screens show that the server will serve, but whose route does not exist yet. They are
 * kept here, and nowhere else, so that when the route lands the word is replaced by the served one
 * in one place (`pendingWords.test.ts` fails if a component holds its own copy). Each entry names
 * the lane that owes the served word (INTERFACE section 16).
 */

/** Owed by L-J2: the look-up job's status words (served with the job). */
export const LOOKUP_WORDS = {
  notStarted: 'The look-up did not start',
  notFinished: 'The look-up did not finish',
  busy: 'Looking at this photo',
  tooLong: 'The look-up is taking too long.',
  again: 'Ask again',
} as const;
