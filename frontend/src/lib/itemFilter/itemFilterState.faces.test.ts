import { describe, expect, it } from 'vitest';
import { ItemFilterState } from './itemFilterState.svelte';

describe('the box and face filters', () => {
  it('write every key to the query, the body and the URL and read it back', () => {
    const s = new ItemFilterState();
    s.setValue('min_box_sharpness', '12.5');
    s.setValue('max_box_exposure', '0.4');
    s.setValue('face_eyes', 'closed');
    s.setValue('face_smiling', 'true');
    s.setValue('min_face_sharpness', '30');
    const want = {
      min_box_sharpness: 12.5,
      max_box_exposure: 0.4,
      face_eyes: 'closed',
      face_smiling: true,
      min_face_sharpness: 30,
    };
    expect(s.toQuery()).toMatchObject(want);
    expect(s.toBody()).toMatchObject(want);
    const params = new URLSearchParams();
    s.toUrl(params);
    expect(params.get('face_eyes')).toBe('closed');
    const back = new ItemFilterState();
    back.fromUrl(params);
    expect(back.toQuery()).toMatchObject(want);
    expect(back.valueOf('face_smiling')).toBe('true');
    expect(back.valueOf('min_face_sharpness')).toBe('30');
  });

  it('clear with an empty value, with clear() and through the chip', () => {
    const s = new ItemFilterState();
    s.setValue('face_eyes', 'open');
    s.setValue('face_smiling', 'false');
    expect(s.toQuery()).toMatchObject({ face_eyes: 'open', face_smiling: false });
    expect(s.chips().map((c) => c.param)).toEqual(['face_eyes', 'face_smiling']);
    s.chips()[0].clear();
    expect(s.faceEyes).toBeNull();
    s.setValue('face_smiling', '');
    expect(s.isEmpty).toBe(true);
    s.setValue('min_face_sharpness', '5');
    s.clear();
    expect(s.minFaceSharpness).toBeNull();
    expect(s.toQuery()).toEqual({});
  });

  it('drop an eyes value that is neither open nor closed', () => {
    const s = new ItemFilterState();
    s.setValue('face_eyes', 'squint');
    expect(s.faceEyes).toBeNull();
  });
});
