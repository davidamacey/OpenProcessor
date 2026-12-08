import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  BEACON_MAX_IDS,
  BEACON_MIN_GAP_MS,
  VIEW_DWELL_MS,
  ViewBeacon,
} from '$lib/library/viewBeacon';

let clock = 0;
beforeEach(() => {
  vi.useFakeTimers();
  clock = 1_000_000;
});
afterEach(() => vi.useRealTimers());

const make = () => {
  const send = vi.fn().mockResolvedValue(undefined);
  const beacon = new ViewBeacon(send, () => clock);
  return { send, beacon };
};
const tick = (ms: number) => {
  clock += ms;
  vi.advanceTimersByTime(ms);
};

describe('ViewBeacon.noteAfterDwell', () => {
  it('writes nothing for a photo that is left before the dwell is over', () => {
    const { send, beacon } = make();
    const cancel = beacon.noteAfterDwell('a');
    tick(VIEW_DWELL_MS - 1);
    cancel();
    tick(BEACON_MIN_GAP_MS * 2);
    beacon.flushAll();
    expect(send).not.toHaveBeenCalled();
  });

  it('counts a photo that stayed open for the whole dwell', () => {
    const { send, beacon } = make();
    beacon.noteAfterDwell('a');
    tick(VIEW_DWELL_MS);
    tick(1);
    expect(send).toHaveBeenCalledWith(['a']);
  });
});

describe('ViewBeacon', () => {
  it('sends the first view at once and holds the next for ten seconds', () => {
    const { send, beacon } = make();
    beacon.note('a');
    tick(0);
    expect(send).toHaveBeenCalledTimes(1);
    expect(send).toHaveBeenLastCalledWith(['a']);
    beacon.note('b');
    beacon.note('c');
    tick(BEACON_MIN_GAP_MS - 1);
    expect(send).toHaveBeenCalledTimes(1);
    tick(1);
    expect(send).toHaveBeenCalledTimes(2);
    expect(send).toHaveBeenLastCalledWith(['b', 'c']);
  });

  it('sends one id once, however often it is opened', () => {
    const { send, beacon } = make();
    beacon.note('a');
    tick(0);
    beacon.note('b');
    beacon.note('b');
    beacon.note('b');
    tick(BEACON_MIN_GAP_MS);
    expect(send).toHaveBeenLastCalledWith(['b']);
  });

  it('never sends more than 200 ids in one post', () => {
    const { send, beacon } = make();
    for (let i = 0; i < 450; i++) beacon.note(`p${i}`);
    tick(0);
    expect(send.mock.calls[0]![0]).toHaveLength(BEACON_MAX_IDS);
    tick(BEACON_MIN_GAP_MS);
    tick(BEACON_MIN_GAP_MS);
    expect(send.mock.calls.map((c) => c[0].length)).toEqual([200, 200, 50]);
  });

  it('sends everything waiting when the page hides, in chunks of 200', () => {
    const { send, beacon } = make();
    beacon.note('first');
    tick(0);
    for (let i = 0; i < 250; i++) beacon.note(`p${i}`);
    beacon.flushAll();
    expect(send.mock.calls.slice(1).map((c) => c[0].length)).toEqual([200, 50]);
  });

  it('does not stop on a failed post', async () => {
    const send = vi.fn().mockRejectedValue(new Error('offline'));
    const beacon = new ViewBeacon(send, () => clock);
    beacon.note('a');
    tick(0);
    await Promise.resolve();
    beacon.note('b');
    tick(BEACON_MIN_GAP_MS);
    expect(send).toHaveBeenCalledTimes(2);
  });
});
