import { afterEach, describe, expect, it } from 'vitest';
import { resetForProjectChange } from '$lib/projectChange';
import { detectorVisibilityStore as store } from './detectorVisibility.svelte';

afterEach(() => store.reset());

describe('detectorVisibilityStore', () => {
  it('keys the choice by the served id and toggles it back', () => {
    expect(store.isHidden('yolo@1')).toBe(false);
    store.toggle('yolo@1');
    expect(store.isHidden('yolo@1')).toBe(true);
    expect(store.isHidden('yolo@2')).toBe(false);
    store.toggle('yolo@1');
    expect(store.isHidden('yolo@1')).toBe(false);
  });

  it('is cleared by a project change', () => {
    store.toggle('plates');
    resetForProjectChange();
    expect(store.hidden.size).toBe(0);
  });
});
