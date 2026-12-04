import { describe, expect, it, vi } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import ConfigDescriptionField from './ConfigDescriptionField.svelte';

describe('ConfigDescriptionField', () => {
  it('shows a long description in full in a growing text box, not cut in a one-line input', () => {
    const long = 'Detects every car, truck and van at 0.98 recall on the training set';
    const el = mountUi(ConfigDescriptionField, {
      ed: {
        viewing: null,
        editable: true,
        draftDescription: long,
        setDescription: vi.fn(),
      },
    });
    const box = el.querySelector('textarea')!;
    expect(box.value).toBe(long);
    expect(box.className).toContain('field-sizing-content');
    expect(el.querySelector('input')).toBeNull();
  });
});
