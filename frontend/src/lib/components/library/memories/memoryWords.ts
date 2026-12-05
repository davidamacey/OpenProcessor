/**
 * The words and sizes of the memory screens for the values the contract fixes: a memory's state,
 * a track's mood and a render preset. The wire serves the value, not a sentence, so the person's
 * words live here; `memoryWords.test.ts` pins every key to the enums of the generated library
 * models, so a value the backend adds or drops fails there instead of showing as a raw code.
 */
import type { MusicTrack, RenderRequest } from '$contracts/ts/libraryWire';

export const STATE_WORDS: Record<string, string> = {
  suggested: 'Suggested',
  saved: 'Saved',
  dismissed: 'Dismissed',
};

/** What each state means and what to do about it, said once on the page. */
export const STATE_HELP: Record<string, string> = {
  suggested:
    'Suggested: the library made this memory for you. Save it to keep it, or dismiss it.',
  saved: 'Saved: you kept this memory. It stays in your list.',
  dismissed: 'Dismissed: hidden from your suggestions. Restore it to bring it back.',
};

/** What Save and Dismiss do, as a tooltip on each. */
export const ACT_HELP = {
  save: 'Keep this memory in your Saved list',
  dismiss: 'Hide this memory from your suggestions; you can restore it later',
  dismissSaved: 'Take this memory out of your Saved list; you can restore it later',
  finish: 'Stop waiting for more photos and make this memory from the photos it has now',
} as const;

/** The states the memories list can be narrowed to, in the order the tabs show them. */
export const STATE_TABS = ['suggested', 'saved', 'dismissed'] as const;

/** A memory's stage; the wire serves the value and the person's word lives here. */
export const STAGE_WORDS: Record<string, string> = {
  draft: 'Still collecting',
  ready: 'Ready',
};

/** The stage whose memories are still waiting for photos (`GET {L}/memories?stage=`). */
export const STAGE_DRAFT = 'draft';

export const MOOD_WORDS: Record<string, string> = {
  calm: 'Calm',
  warm: 'Warm',
  upbeat: 'Upbeat',
};

/** What a mood choice or a Mood column shows for a track with no mood. */
export const NO_MOOD = 'None';

export interface PresetFacts {
  label: string;
  /** The output size in pixels: the stage of the preview takes its shape from it. */
  width: number;
  height: number;
}

export const PRESETS: Record<RenderRequest['preset'], PresetFacts> = {
  landscape_1080p: { label: 'Landscape, 1080p', width: 1920, height: 1080 },
  portrait_1080p: { label: 'Portrait, 1080p', width: 1080, height: 1920 },
  square_1080p: { label: 'Square, 1080p', width: 1080, height: 1080 },
};

/** What a render's status says while the dialog follows it. */
export const RENDER_STATUS_WORDS: Record<string, string> = {
  queued: 'Waiting to start',
  running: 'Making the video',
  done: 'Ready',
  failed: 'Not made',
  stale: 'Unavailable',
};

/** The statuses after which the render does not change any more. */
export const RENDER_ACTIVE = ['queued', 'running'] as const;

export function presetFacts(preset: string): PresetFacts | null {
  return (PRESETS as Record<string, PresetFacts>)[preset] ?? null;
}

export function moodWord(mood: MusicTrack['mood']): string {
  return mood === null ? NO_MOOD : (MOOD_WORDS[mood] ?? mood);
}
