/**
 * The detector choice of the training set: read `GET {P}/training_set`, and save every change at
 * once with `PUT {P}/training_set/detectors`, sending back the revision it was read at. Nothing
 * here decides which objects count: the rows, the labels and the counts are served, a switch
 * sends the served ids of the detectors now off, and a stale revision (a 409) keeps the server's
 * own sentence and offers a re-read.
 */
import { getTrainingSet, saveTrainingDetectors } from '$lib/api_export';
import { ApiError, apiErrorText } from '$lib/api_errors';
import type { TrainingSet, TrainingSetSaved } from '$lib/types_export';

export interface TrainingSetDeps {
  read: (signal?: AbortSignal) => Promise<TrainingSet>;
  save: (
    body: { excluded_detectors: string[]; expected_revision: number },
    signal?: AbortSignal,
  ) => Promise<TrainingSetSaved>;
}

const DEFAULT_DEPS: TrainingSetDeps = {
  read: getTrainingSet,
  save: saveTrainingDetectors,
};

export type TrainingSetPhase = 'loading' | 'ready' | 'error';

export function createTrainingSetController(deps: TrainingSetDeps = DEFAULT_DEPS) {
  let phase = $state<TrainingSetPhase>('loading');
  let data = $state<TrainingSet | null>(null);
  let error = $state<string | null>(null);
  /** The id being saved (its checkbox shows busy), or null. */
  let savingId = $state<string | null>(null);
  let saved = $state(false);
  /** The served sentence of a 409; a re-read clears it. */
  let conflict = $state<string | null>(null);
  let saveError = $state<string | null>(null);
  let gen = 0;

  async function load(): Promise<void> {
    const mine = ++gen;
    // A re-read keeps the rows on screen; only the first read shows the loading state.
    if (data == null) phase = 'loading';
    error = null;
    try {
      const res = await deps.read();
      if (mine !== gen) return;
      // Fresh rows and revision supersede a stale-revision refusal; "Saved" stays: the page
      // re-reads the counts after every save.
      conflict = null;
      if (!Array.isArray(res?.detectors)) {
        throw new Error('The server answered without a list of detectors.');
      }
      data = res;
      phase = 'ready';
    } catch (e) {
      if (mine !== gen) return;
      data = null;
      error = apiErrorText(e);
      phase = 'error';
    }
  }

  /** Switch one detector on or off and save at once; resolves true when the server saved it. */
  async function setIncluded(id: string, included: boolean): Promise<boolean> {
    if (data == null || savingId != null) return false;
    const excluded = data.detectors
      .filter((d) => (d.id === id ? !included : !d.in_training_set))
      .map((d) => d.id);
    savingId = id;
    saved = false;
    saveError = null;
    conflict = null;
    try {
      const res = await deps.save({
        excluded_detectors: excluded,
        expected_revision: data.revision,
      });
      const off = res.excluded_detectors;
      data = {
        revision: res.revision,
        detectors: data.detectors.map((d) => ({
          ...d,
          in_training_set: !off.includes(d.id),
        })),
      };
      saved = true;
      return true;
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) conflict = apiErrorText(e);
      else saveError = apiErrorText(e);
      return false;
    } finally {
      savingId = null;
    }
  }

  return {
    get phase() {
      return phase;
    },
    get data() {
      return data;
    },
    get error() {
      return error;
    },
    get savingId() {
      return savingId;
    },
    get saved() {
      return saved;
    },
    get conflict() {
      return conflict;
    },
    get saveError() {
      return saveError;
    },
    load,
    setIncluded,
  };
}

export type TrainingSetController = ReturnType<typeof createTrainingSetController>;
