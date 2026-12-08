/**
 * The words of text on an object, as the server serves them (`GET {P}/identity_text/words`): the
 * label and help line of every mode, match kind, tier, plate state, unavailable reason and plate
 * control, and the two sentences of an empty screen. A screen holds no word of its own, and an id the answer lacks is shown as its humanised
 * id, never hidden. One read serves every screen of a session: `ensure()` asks once, joins a read
 * in flight, and asks again only after a failure.
 */
import { getIdentityTextWords } from '$lib/api_identityText';
import { apiErrorText } from '$lib/api_errors';
import type { MediaNoun } from '$lib/library/mediaKind';
import { humanizeId } from '$lib/humanizeId';
import type { IdentityTextWord, IdentityTextWords } from '$contracts/ts/libraryWire';

let served = $state<IdentityTextWords | null>(null);
let failure = $state<string | null>(null);
let inflight: Promise<void> | null = null;

const wordsOf = (
  group: Record<string, IdentityTextWord> | undefined,
  id: string,
): IdentityTextWord => group?.[id] ?? { label: humanizeId(id), help: '' };

export const identityTextWords = {
  /** True once the answer is in; the screens that draw its sentences wait for it. */
  get ready(): boolean {
    return served !== null;
  },
  /** The served sentence of why the read failed, or null. */
  get error(): string | null {
    return failure;
  },
  get offSentence(): string {
    return served?.off_sentence ?? '';
  },
  get noPhotosSentence(): string {
    return served?.no_photos_sentence ?? '';
  },
  mode: (id: string): IdentityTextWord => wordsOf(served?.modes, id),
  match: (id: string): IdentityTextWord => wordsOf(served?.matches, id),
  tier: (id: string): IdentityTextWord => wordsOf(served?.tiers, id),
  /** How the two readers stand to each other (`agree`, `disagree`, `single`). */
  agreement: (id: string): IdentityTextWord => wordsOf(served?.agreements, id),
  /** What the plate row of a photo or video says (`{kind}` is the item's noun) while it shows no reading (`pending`, `none_found`). */
  state: (id: string, noun: MediaNoun = 'photo'): IdentityTextWord => {
    const w = wordsOf(served?.states, id);
    return {
      label: w.label.replaceAll('{kind}', noun),
      help: w.help.replaceAll('{kind}', noun),
    };
  },
  /** Why plates cannot be read here, by the served reason id. */
  unavailable: (reason: string): IdentityTextWord => wordsOf(served?.unavailable, reason),
  /** A button, chip or switch of the plate screens by its control id; its help is the sentence of
   *  its confirm. */
  control: (id: string): IdentityTextWord => wordsOf(served?.controls, id),
  /** Read the words unless they are in; never rejects, a failure is `error`. */
  ensure(): Promise<void> {
    if (served) return Promise.resolve();
    inflight ??= getIdentityTextWords()
      .then((words) => {
        served = words;
        failure = null;
      })
      .catch((e: unknown) => {
        failure = apiErrorText(e);
      })
      .finally(() => {
        inflight = null;
      });
    return inflight;
  },
  /** Forget the answer (tests). */
  reset(): void {
    served = null;
    failure = null;
    inflight = null;
  },
};
