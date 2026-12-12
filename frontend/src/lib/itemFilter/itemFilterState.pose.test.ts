import { describe, expect, it } from 'vitest';
import { ItemFilterState, withoutCropsOnly } from './itemFilterState.svelte';

describe('the pose filter (has_pose)', () => {
  it('writes has_pose to the query, the body and the URL, and reads it back', () => {
    const s = new ItemFilterState();
    s.setValue('has_pose', 'true');
    expect(s.hasPose).toBe(true);
    expect(s.toQuery()).toMatchObject({ has_pose: true });
    expect(s.toBody()).toMatchObject({ has_pose: true });
    const params = new URLSearchParams();
    s.toUrl(params);
    expect(params.get('has_pose')).toBe('true');
    const back = new ItemFilterState();
    back.fromUrl(params);
    expect(back.hasPose).toBe(true);
    back.fromUrl(new URLSearchParams('has_pose=false'));
    expect(back.hasPose).toBe(false);
  });

  it('is unset by an empty value, has a removable chip and clears', () => {
    const s = new ItemFilterState();
    s.setValue('has_pose', 'false');
    expect(s.valueOf('has_pose')).toBe('false');
    const chip = s.chips().find((c) => c.param === 'has_pose')!;
    expect(chip.label).toBe('Without pose');
    chip.clear();
    expect(s.hasPose).toBeNull();
    s.setValue('has_pose', 'true');
    expect(s.chips().find((c) => c.param === 'has_pose')!.label).toBe('With pose');
    s.clear();
    expect(s.hasPose).toBeNull();
    s.setValue('has_pose', '');
    expect(s.isEmpty).toBe(true);
  });

  it('is left out of the routes that do not declare it', () => {
    const s = new ItemFilterState();
    s.setValue('has_pose', 'true');
    expect(s.toQuery(withoutCropsOnly)).not.toHaveProperty('has_pose');
  });
});
