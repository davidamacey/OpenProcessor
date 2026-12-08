import { describe, expect, it } from 'vitest';
import { trainingSetFilter } from './trainingSetFilter';

describe('trainingSetFilter', () => {
  it('"in" names what an export writes, in the query and in the selection alike', () => {
    const { query, selection } = trainingSetFilter('in', ['a@1', 'b']);
    expect(query).toEqual({ in_training_set: true, detector_id: ['a@1', 'b'] });
    expect(selection).toEqual({
      filter: { in_training_set: true, detectors: ['a@1', 'b'] },
    });
  });

  it('"out" names the objects a person left out, with the excluded ones shown', () => {
    const { query, selection } = trainingSetFilter('out', ['a@1']);
    expect(query).toEqual({
      excluded_reason: ['left_out_of_training'],
      include_excluded: true,
      detector_id: ['a@1'],
    });
    expect(selection).toEqual({
      filter: { excluded_reason: ['left_out_of_training'], detectors: ['a@1'] },
      include_excluded: true,
    });
  });

  it('an empty detector list leaves the detector out of both spellings', () => {
    for (const mode of ['in', 'out'] as const) {
      const { query, selection } = trainingSetFilter(mode, []);
      expect(query).not.toHaveProperty('detector_id');
      expect(selection.filter).not.toHaveProperty('detectors');
    }
  });

  it('the ids are passed through untouched, never split or rebuilt', () => {
    const odd = 'model@v1.2@x';
    expect(trainingSetFilter('in', [odd]).query.detector_id).toEqual([odd]);
    expect(trainingSetFilter('in', [odd]).selection.filter?.detectors).toEqual([odd]);
  });
});
