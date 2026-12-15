import { describe, expect, it } from 'vitest';
import { cohortEndpointKind } from './cohorts';

describe('cohortEndpointKind (structural dispatch, not path === literal)', () => {
  it('recognizes training_candidates under any base path', () => {
    expect(cohortEndpointKind('/gadgets/training_candidates')).toBe(
      'training_candidates',
    );
  });

  it('recognizes training_candidates under the /regions base', () => {
    expect(cohortEndpointKind('/regions/training_candidates')).toBe(
      'training_candidates',
    );
  });

  it("recognizes a hypothetical second slot's differently-based endpoint cohort", () => {
    expect(cohortEndpointKind('/widgets/training_candidates')).toBe(
      'training_candidates',
    );
  });

  it('recognizes /crops regardless of base; the model_disagreements cohort rides on it', () => {
    expect(cohortEndpointKind('/crops')).toBe('crops');
    expect(cohortEndpointKind('/review/model_disagreements')).toBeNull();
  });

  it('fails closed (null) for an unrecognized endpoint shape', () => {
    expect(cohortEndpointKind('/regions/suspected_false_positives')).toBeNull();
  });
});
