import { describe, expect, it } from 'vitest';
import { CueShifter } from './cueShift';

const cue = (startTime: number, endTime: number) => ({ startTime, endTime });
const tracksOf = (...cueLists: Array<Array<ReturnType<typeof cue>> | null>) =>
  cueLists.map((cues) => ({ cues })) as unknown as TextTrackList;

describe('CueShifter', () => {
  it('moves every cue of every track by the shift from the stored times', () => {
    const board = [cue(0, 2), cue(2, 4)];
    const words = [cue(1, 3)];
    const shifter = new CueShifter();
    shifter.apply(tracksOf(board, words), 0.5);
    expect(board.map((c) => [c.startTime, c.endTime])).toEqual([
      [0.5, 2.5],
      [2.5, 4.5],
    ]);
    expect(words[0].startTime).toBe(1.5);
  });

  it('does not add the shift twice, and follows a changed shift from the stored times', () => {
    const board = [cue(0, 2)];
    const shifter = new CueShifter();
    shifter.apply(tracksOf(board), 0.5);
    shifter.apply(tracksOf(board), 0.5);
    expect(board[0].startTime).toBe(0.5);
    shifter.apply(tracksOf(board), 0);
    expect([board[0].startTime, board[0].endTime]).toEqual([0, 2]);
  });

  it('leaves cues untouched at shift 0 and skips a track whose cues are not loaded', () => {
    const board = [cue(1, 2)];
    const shifter = new CueShifter();
    shifter.apply(tracksOf(board, null), 0);
    expect([board[0].startTime, board[0].endTime]).toEqual([1, 2]);
  });
});
