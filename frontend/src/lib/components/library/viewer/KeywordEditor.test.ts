/**
 * The keyword editor names the item it edits: a video's keywords are "on this video", and the
 * help sentence does not call it a photo.
 */
import { describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({ getKeywords: vi.fn(), postKeywords: vi.fn() }));
vi.mock('$lib/api_libraryMetadata', () => api);
api.getKeywords.mockResolvedValue({ keywords: [] });

import KeywordEditor from '$components/library/viewer/KeywordEditor.svelte';
import { mountUi } from '$lib/test/mountUi';

const mount = (noun?: 'photo' | 'video') =>
  mountUi(KeywordEditor, {
    mediaIds: ['m1'],
    current: ['Travel/Portugal'],
    ...(noun ? { noun } : {}),
    onclose: vi.fn(),
    onchanged: vi.fn(),
  });
const text = () => document.body.textContent ?? '';

describe('KeywordEditor wording', () => {
  it('says photo by default', () => {
    mount();
    expect(text()).toContain('Keywords on this photo');
    expect(text()).toContain('organize photos');
  });

  it('says video for a video', () => {
    mount('video');
    expect(text()).toContain('Keywords on this video');
    expect(text()).toContain('organize videos');
    expect(text()).not.toContain('photo');
  });
});
