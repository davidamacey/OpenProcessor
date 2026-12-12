/**
 * What the plate-text panel decides from served values: which state a photo's plate row is in
 * and what a reading offers (check it, use one reader's text). Every sentence is served or an id
 * the server named; nothing here knows how a plate is read or folded.
 */
import type { PlateTextReading, PhotoPlateText } from '$contracts/ts/libraryWire';

/** The states of a photo's plate row, as the server names them. */
export type PlatePhase = 'off' | 'pending' | 'done' | 'none_found';
const PHASES: readonly PlatePhase[] = ['off', 'pending', 'done', 'none_found'];

/** The state of a photo's plate row; a state this build does not know is shown as pending, the
 *  one that asks nothing of the person. */
export function platePhase(plateText: Pick<PhotoPlateText, 'state'>): PlatePhase {
  return PHASES.find((p) => p === plateText.state) ?? 'pending';
}

/** The row's readings are read only when the photo holds some. */
export const hasReadings = (plateText: Pick<PhotoPlateText, 'state'>): boolean =>
  platePhase(plateText) === 'done';

/** The readers disagree: the person is asked to check the plate. */
export const needsCheck = (reading: Pick<PlateTextReading, 'agreement'>): boolean =>
  reading.agreement === 'disagree';

/** A person typed or chose this text; a later automatic reading never replaces it. */
export const isPersonText = (reading: Pick<PlateTextReading, 'source'>): boolean =>
  reading.source === 'person';

export interface ReaderText {
  reader: string;
  text: string;
}

/** The texts the readers gave when they disagree, by reader id, the shown reading's reader first;
 *  none when they agree or a person typed it. A text equal to the shown one is not an offer. */
export function otherReadings(
  reading: Pick<PlateTextReading, 'texts' | 'reader' | 'text' | 'agreement'>,
): ReaderText[] {
  if (reading.agreement !== 'disagree' || !reading.texts) return [];
  return Object.entries(reading.texts)
    .map(([reader, text]) => ({ reader, text }))
    .sort(
      (a, b) =>
        Number(b.reader === reading.reader) - Number(a.reader === reading.reader) ||
        a.reader.localeCompare(b.reader),
    );
}
