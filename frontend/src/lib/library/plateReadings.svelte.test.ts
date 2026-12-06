/**
 * The readings of the open photo: one read however many parts ask, a write shows the answer it
 * gets, and a refusal shows the server's own sentence over a fresh read (so a conflict with
 * another edit is never edited blind).
 */
import { describe, expect, it, vi } from 'vitest';
import type {
  IdentityTextReading,
  PhotoIdentityTextReadings,
} from '$contracts/ts/libraryWire';
import { ApiError } from '$lib/api_errors';
import { PlateReadings, type PlateApi } from './plateReadings.svelte';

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
const answer = (...readings: IdentityTextReading[]): PhotoIdentityTextReadings => ({
  image_id: 'p1',
  readings,
});
function api(over: Partial<PlateApi> = {}): PlateApi {
  return {
    get: vi.fn().mockResolvedValue(answer(reading())),
    correct: vi.fn(),
    reject: vi.fn(),
    draw: vi.fn(),
    ...over,
  } as PlateApi;
}
const refusal = (error: string, message: string, status = 400): ApiError =>
  new ApiError(status, '/x', { detail: { error, message } });

describe('the readings of the open photo', () => {
  it('reads once for a photo however many parts ask, and again when forced', async () => {
    const a = api();
    const store = new PlateReadings(a);
    await Promise.all([store.ensure('p1'), store.ensure('p1')]);
    await store.ensure('p1');
    expect(a.get).toHaveBeenCalledTimes(1);
    expect(store.readings).toHaveLength(1);
    await store.ensure('p1', true);
    expect(a.get).toHaveBeenCalledTimes(2);
  });

  it('does not ask again by itself after a failed read, only when forced', async () => {
    const get = vi
      .fn()
      .mockRejectedValueOnce(refusal('x', 'Plates are down.', 500))
      .mockResolvedValueOnce(answer(reading()));
    const store = new PlateReadings(api({ get }));
    await store.ensure('p1');
    expect(store.status).toBe('failed');
    await store.ensure('p1');
    expect(get).toHaveBeenCalledTimes(1);
    await store.ensure('p1', true);
    expect(store.status).toBe('ready');
  });

  it('drops the previous photo readings when another photo opens', async () => {
    const a = api();
    const store = new PlateReadings(a);
    await store.ensure('p1');
    const next = store.ensure('p2');
    expect(store.readings).toEqual([]);
    await next;
    expect(store.imageId).toBe('p2');
  });

  it('is off, with the served sentence, while plate reading is off', async () => {
    const a = api({
      get: vi
        .fn()
        .mockRejectedValue(refusal('identity_text_off', 'Plate reading is off.')),
    });
    const store = new PlateReadings(a);
    await store.ensure('p1');
    expect(store.status).toBe('off');
    expect(store.error).toBe('Plate reading is off.');
  });

  it('shows the readings a correction answers', async () => {
    const fixed = reading({ text: 'AB-124-CD', source: 'person', tier: null });
    const a = api({ correct: vi.fn().mockResolvedValue(answer(fixed)) });
    const store = new PlateReadings(a);
    await store.ensure('p1');
    const ok = await store.correct(store.readings[0]!, 'AB-124-CD');
    expect(ok).toBe(true);
    expect(a.correct).toHaveBeenCalledWith('p1', 'v1', 'b1', { text: 'AB-124-CD' });
    expect(store.readings[0]!.text).toBe('AB-124-CD');
  });

  it('removes a reading that is not a plate', async () => {
    const a = api({ reject: vi.fn().mockResolvedValue(answer()) });
    const store = new PlateReadings(a);
    await store.ensure('p1');
    expect(await store.reject(store.readings[0]!)).toBe(true);
    expect(store.readings).toEqual([]);
  });

  it('shows the server sentence over a fresh read when a write is refused', async () => {
    const current = reading({ text: 'XY-999-ZZ', source: 'person' });
    const get = vi
      .fn()
      .mockResolvedValueOnce(answer(reading()))
      .mockResolvedValueOnce(answer(current));
    const a = api({
      get,
      correct: vi
        .fn()
        .mockRejectedValue(refusal('reading_not_found', 'That plate is gone.', 404)),
    });
    const store = new PlateReadings(a);
    await store.ensure('p1');
    expect(await store.correct(store.readings[0]!, 'AB-124-CD')).toBe(false);
    expect(store.error).toBe('That plate is gone.');
    expect(store.readings[0]!.text).toBe('XY-999-ZZ');
    expect(store.busy).toBe(false);
  });

  it('refuses a second write while one is in flight', async () => {
    let finish: (v: PhotoIdentityTextReadings) => void = () => {};
    const a = api({
      correct: vi.fn().mockReturnValue(new Promise((r) => (finish = r))),
    });
    const store = new PlateReadings(a);
    await store.ensure('p1');
    const first = store.correct(store.readings[0]!, 'A');
    expect(await store.correct(store.readings[0]!, 'B')).toBe(false);
    finish(answer(reading({ text: 'A' })));
    expect(await first).toBe(true);
    expect(a.correct).toHaveBeenCalledTimes(1);
  });

  it('draws a plate by its box and text and shows the readings the server answers', async () => {
    const drawn = reading({ box_id: 'b9', text: 'ZZ-99', source: 'person', tier: null });
    const draw = vi.fn().mockResolvedValue(answer(reading(), drawn));
    const store = new PlateReadings(api({ draw }));
    await store.ensure('p1');
    store.drawing = true;
    expect(await store.draw('p1', [0.4, 0.5, 0.5, 0.6], 'ZZ-99')).toBe(true);
    expect(draw).toHaveBeenCalledWith('p1', {
      bbox_norm: [0.4, 0.5, 0.5, 0.6],
      text: 'ZZ-99',
    });
    expect(store.readings.map((r) => r.box_id)).toEqual(['b1', 'b9']);
  });

  it('shows the server sentence when a drawn plate lies on no vehicle', async () => {
    const draw = vi
      .fn()
      .mockRejectedValue(
        refusal('box_outside_vehicle', 'The box is outside every vehicle.', 422),
      );
    const store = new PlateReadings(api({ draw }));
    await store.ensure('p1');
    expect(await store.draw('p1', [0, 0, 0.1, 0.1], 'ZZ99')).toBe(false);
    expect(store.error).toBe('The box is outside every vehicle.');
  });

  it('stops asking for a box when it is reset', async () => {
    const store = new PlateReadings(api());
    store.drawing = true;
    store.reset();
    expect(store.drawing).toBe(false);
  });
});
