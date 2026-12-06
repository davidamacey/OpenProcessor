import { describe, expect, it } from 'vitest';
import { librarySettings } from '$lib/test/fixtures/libraryWire';
import { modeAfterToggle, plateSwitch } from './plateSwitch';

describe('the library plate switch', () => {
  it('is on when the library reads plates', () => {
    expect(plateSwitch(librarySettings({ identity_text_mode: 'raw' })).on).toBe(true);
    expect(plateSwitch(librarySettings({ identity_text_mode: 'off' })).on).toBe(false);
  });

  it('says why it cannot be turned on when the detector is not installed', () => {
    const s = plateSwitch(
      librarySettings({
        identity_text_mode: 'off',
        identity_text_available: false,
        identity_text_unavailable_reason: 'model_not_built',
      }),
    );
    expect(s).toMatchObject({ unavailable: true, reason: 'model_not_built', on: false });
  });

  it('says the plate reader is missing when PP-OCR reads alone', () => {
    expect(
      plateSwitch(librarySettings({ identity_text_reader: 'ocr_only' })).singleReader,
    ).toBe(true);
    expect(
      plateSwitch(librarySettings({ identity_text_reader: 'pair' })).singleReader,
    ).toBe(false);
  });

  it('turns a click into the mode it asks for', () => {
    expect(modeAfterToggle(true)).toBe('raw');
    expect(modeAfterToggle(false)).toBe('off');
  });
});
