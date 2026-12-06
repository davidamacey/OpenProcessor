import { describe, expect, it } from 'vitest';
import type { IdentityTextReading } from '$contracts/ts/libraryWire';
import {
  hasReadings,
  isPersonText,
  needsCheck,
  otherReadings,
  platePhase,
} from './plateView';

const reading = (over: Partial<IdentityTextReading> = {}): IdentityTextReading => ({
  vehicle_item: 'v1',
  box_id: 'b1',
  bbox_norm: [0.1, 0.1, 0.2, 0.2],
  text: 'AB-123-CD',
  tier: 'confident',
  agreement: 'agree',
  texts: null,
  reader: 'line_reader',
  source: 'machine',
  ...over,
});

describe('the state of a photo plate row', () => {
  it('knows the five served states', () => {
    for (const state of ['off', 'unavailable', 'pending', 'done', 'none_found']) {
      expect(platePhase({ state })).toBe(state);
    }
  });

  it('treats a state it does not know as pending, which asks nothing of the person', () => {
    expect(platePhase({ state: 'queued_for_review' })).toBe('pending');
  });

  it('reads the readings only when the photo holds some', () => {
    expect(hasReadings({ state: 'done' })).toBe(true);
    for (const state of ['off', 'unavailable', 'pending', 'none_found']) {
      expect(hasReadings({ state })).toBe(false);
    }
  });
});

describe('what a reading asks of the person', () => {
  it('asks to check a reading whose readers disagree, and only that one', () => {
    expect(
      needsCheck(reading({ agreement: 'disagree', texts: { a: 'x', b: 'y' } })),
    ).toBe(true);
    expect(needsCheck(reading({ agreement: 'agree' }))).toBe(false);
    expect(needsCheck(reading({ agreement: 'single' }))).toBe(false);
  });

  it('marks a text a person typed', () => {
    expect(isPersonText(reading({ source: 'person' }))).toBe(true);
    expect(isPersonText(reading())).toBe(false);
  });

  it('offers both texts when the readers disagree, the shown reader first', () => {
    const r = reading({
      agreement: 'disagree',
      reader: 'ocr',
      texts: { line_reader: 'AB-123-CD', ocr: 'A8-123-CD' },
    });
    expect(otherReadings(r)).toEqual([
      { reader: 'ocr', text: 'A8-123-CD' },
      { reader: 'line_reader', text: 'AB-123-CD' },
    ]);
  });

  it('offers nothing when the readers agree or a person typed the text', () => {
    expect(otherReadings(reading())).toEqual([]);
    expect(otherReadings(reading({ source: 'person', agreement: 'single' }))).toEqual([]);
  });
});
