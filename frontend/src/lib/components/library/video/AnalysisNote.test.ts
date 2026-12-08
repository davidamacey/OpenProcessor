import { describe, expect, it } from 'vitest';
import type { VideoAnalysis } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import AnalysisNote from './AnalysisNote.svelte';

const analysis = (over: Partial<VideoAnalysis>): VideoAnalysis => ({
  state: 'analysing',
  words: 'Analyzing this video.',
  progress: 0.4,
  windows_done: 2,
  windows_total: 5,
  eta_words: null,
  poster_t_s: null,
  refusal: null,
  analysed_at: null,
  ...over,
});
const note = (a: VideoAnalysis | null) => mountUi(AnalysisNote, { analysis: a });
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`);

describe('AnalysisNote', () => {
  it('says the served words and shows the share done while it analyses', () => {
    const el = note(analysis({}));
    expect(q(el, 'video-analysis-words')!.textContent).toBe('Analyzing this video.');
    expect(q(el, 'video-analysis-progress')!.getAttribute('aria-valuenow')).toBe('40');
  });

  it('shows no bar before the length is known, and none when waiting', () => {
    expect(q(note(analysis({ progress: null })), 'video-analysis-progress')).toBeNull();
    const waiting = note(
      analysis({ state: 'waiting', words: 'Waiting to be analyzed.', progress: null }),
    );
    expect(q(waiting, 'video-analysis-words')!.textContent).toBe(
      'Waiting to be analyzed.',
    );
  });

  it('says the served reason of a refusal, in the warning style', () => {
    const el = note(
      analysis({
        state: 'refused',
        words: 'This video is too long.',
        refusal: 'video_too_long',
      }),
    );
    expect(q(el, 'video-analysis')!.getAttribute('data-state')).toBe('refused');
    expect(q(el, 'video-analysis-words')!.textContent).toBe('This video is too long.');
  });

  it('shows nothing when it is done or the video was never queued', () => {
    expect(q(note(analysis({ state: 'done' })), 'video-analysis')).toBeNull();
    expect(q(note(null), 'video-analysis')).toBeNull();
  });
});
