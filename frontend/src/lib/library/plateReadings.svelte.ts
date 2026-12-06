/**
 * The plate readings of the photo open in the viewer, shared by the info panel (list and edits)
 * and the box layer over the picture, so both show the same answer and an edit shows in both.
 * One read per photo however many parts ask; every write answers the photo's readings again, so
 * what is shown is what the server holds. A refusal is shown as the server worded it and the
 * readings are read again, so a reading another tab changed or removed is never edited blind.
 */
import {
  correctReading,
  drawReading,
  getPhotoReadings,
  rejectReading,
} from '$lib/api_libraryPlates';
import { apiErrorText, structuredDetail } from '$lib/api_errors';
import type {
  IdentityTextReading,
  PhotoIdentityTextReadings,
} from '$contracts/ts/libraryWire';

export interface PlateApi {
  get: typeof getPhotoReadings;
  correct: typeof correctReading;
  reject: typeof rejectReading;
  draw: typeof drawReading;
}

const API: PlateApi = {
  get: getPhotoReadings,
  correct: correctReading,
  reject: rejectReading,
  draw: drawReading,
};

/** The served code of the refusal that says plate reading is off for the library. */
const OFF = 'identity_text_off';

export class PlateReadings {
  imageId = $state<string | null>(null);
  status = $state<'idle' | 'loading' | 'ready' | 'failed' | 'off'>('idle');
  readings = $state.raw<IdentityTextReading[]>([]);
  /** The server's sentence for the last failure; null when there is none. */
  error = $state<string | null>(null);
  /** A write is in flight. */
  busy = $state(false);
  /** The viewer is waiting for a box to be drawn for a plate the detector missed. */
  drawing = $state(false);

  #abort: AbortController | null = null;
  readonly #api: PlateApi;

  constructor(api: PlateApi = API) {
    this.#api = api;
  }

  #adopt(answer: PhotoIdentityTextReadings): void {
    this.readings = answer.readings;
    this.status = 'ready';
    this.error = null;
  }

  /** Reads the readings of `imageId` unless they are in, on their way or failed; `force` reads again. */
  async ensure(imageId: string, force = false): Promise<void> {
    // A failed read is asked again only on purpose (`force`): an effect that calls this would
    // otherwise retry the failure without end.
    if (!force && this.imageId === imageId && this.status !== 'idle') return;
    this.#abort?.abort();
    const mine = (this.#abort = new AbortController());
    if (this.imageId !== imageId) this.readings = [];
    this.imageId = imageId;
    this.status = 'loading';
    this.error = null;
    try {
      this.#adopt(await this.#api.get(imageId, mine.signal));
    } catch (e) {
      if (mine.signal.aborted) return;
      this.error = apiErrorText(e);
      this.status = structuredDetail(e)?.error === OFF ? 'off' : 'failed';
    }
  }

  /** One write, then the readings it answers; false when the server refused it. */
  async #write(act: () => Promise<PhotoIdentityTextReadings>): Promise<boolean> {
    const imageId = this.imageId;
    if (!imageId || this.busy) return false;
    this.busy = true;
    this.error = null;
    try {
      const answer = await act();
      if (this.imageId === imageId) this.#adopt(answer);
      return true;
    } catch (e) {
      const sentence = apiErrorText(e);
      if (this.imageId === imageId) {
        await this.ensure(imageId, true);
        this.error = sentence;
      }
      return false;
    } finally {
      this.busy = false;
    }
  }

  /** The text a person says the plate holds (or one reader's text chosen with "Use this reading"). */
  correct(reading: IdentityTextReading, text: string): Promise<boolean> {
    return this.#write(() =>
      this.#api.correct(this.imageId!, reading.vehicle_item, reading.box_id, { text }),
    );
  }

  /** "Not a plate": the reading goes and no later pass makes it again. */
  reject(reading: IdentityTextReading): Promise<boolean> {
    return this.#write(() =>
      this.#api.reject(this.imageId!, reading.vehicle_item, reading.box_id),
    );
  }

  /** A plate drawn by hand on `imageId`: its box in the photo and the text; the server finds the
   *  vehicle. A photo with no plate has no readings read yet, so they are read first. */
  async draw(imageId: string, box: readonly number[], text: string): Promise<boolean> {
    await this.ensure(imageId);
    return this.#write(() => this.#api.draw(imageId, { bbox_norm: [...box], text }));
  }

  dismissError(): void {
    this.error = null;
  }

  /** Forget everything (a photo left, or tests). */
  reset(): void {
    this.#abort?.abort();
    this.imageId = null;
    this.status = 'idle';
    this.readings = [];
    this.error = null;
    this.busy = false;
    this.drawing = false;
  }
}

/** The viewer's one instance. */
export const plateReadings = new PlateReadings();
