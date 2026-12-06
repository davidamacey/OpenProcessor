/**
 * The library's plate switch from the served settings: whether it is on, whether it can be turned
 * on here, why not, and whether PP-OCR reads alone. Nothing here knows how a plate is read.
 */
import type { LibrarySettings } from '$contracts/ts/libraryWire';
import { humanizeId } from '$lib/humanizeId';

interface PlateSwitch {
  on: boolean;
  /** The switch cannot be turned on: the plate detector is not installed or the ceiling is off. */
  unavailable: boolean;
  /** Why, as the served id (`model_not_built`, ...); a stand-in label until the server words it. */
  reason: string | null;
  /** `ocr_only`: the plate reader is missing and PP-OCR reads alone. */
  singleReader: boolean;
}

/** The library's plate switch from the served settings. A library that is on stays switchable
 *  to off whatever the detector says. */
export function plateSwitch(
  settings: Pick<
    LibrarySettings,
    | 'identity_text_mode'
    | 'identity_text_available'
    | 'identity_text_unavailable_reason'
    | 'identity_text_reader'
  >,
): PlateSwitch {
  return {
    on: settings.identity_text_mode === 'raw',
    unavailable: !settings.identity_text_available,
    reason: settings.identity_text_unavailable_reason,
    singleReader: settings.identity_text_reader === 'ocr_only',
  };
}

/** A stand-in for a reason the server has not worded: its id, humanised. */
export const reasonText = (reason: string): string => humanizeId(reason);

/** The mode a click on the switch asks for. */
export const modeAfterToggle = (on: boolean): 'raw' | 'off' => (on ? 'raw' : 'off');
