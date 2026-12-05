import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { livePlayback } from '$lib/library/livePlayback.svelte';
import { mountUi } from '$lib/test/mountUi';
import MotionPlayer from './MotionPlayer.svelte';

const photo = (files: Array<{ role: string }> = [{ role: 'motion' }]) =>
  ({
    image_id: 'live-1',
    files: files.map((f) => ({
      role: f.role,
      display_name: `${f.role}.mov`,
      size_bytes: 1,
      format: 'MOV',
      path: `/curation/projects/p/library/photos/live-1/files/${f.role}`,
    })),
  }) as never;

const area = (el: HTMLElement) =>
  el.querySelector<HTMLElement>('[data-testid="motion-player"]')!;
const video = (el: HTMLElement) => el.querySelector('[data-testid="motion-video"]');
const toggle = (el: HTMLElement) =>
  el.querySelector<HTMLButtonElement>('[data-testid="motion-toggle"]')!;
const off = (el: HTMLElement) =>
  el.querySelector<HTMLButtonElement>('[data-testid="motion-live-off"]')!;
const pointer = (el: HTMLElement, type: string, pointerType: string) => {
  area(el).dispatchEvent(new PointerEvent(type, { pointerType, bubbles: true }));
  flushSync();
};

describe('MotionPlayer', () => {
  beforeEach(() => {
    livePlayback.set(true);
    vi.stubGlobal('matchMedia', () => ({ matches: false }));
  });
  afterEach(() => {
    livePlayback.set(true);
    vi.unstubAllGlobals();
  });

  it('plays nothing and loads nothing until the pointer is over the picture', () => {
    const el = mountUi(MotionPlayer, { photo: photo() });
    expect(video(el)).toBeNull();
    pointer(el, 'pointerenter', 'mouse');
    const clip = video(el) as HTMLVideoElement;
    expect(clip.muted).toBe(true);
    expect(clip.getAttribute('src')).toContain('/files/motion');
    pointer(el, 'pointerleave', 'mouse');
    expect(video(el)).toBeNull();
  });

  it('plays while a finger is held on the picture and stops when it lifts', () => {
    const el = mountUi(MotionPlayer, { photo: photo() });
    pointer(el, 'pointerdown', 'touch');
    expect(video(el)).not.toBeNull();
    pointer(el, 'pointerup', 'touch');
    expect(video(el)).toBeNull();
  });

  it('draws nothing for a photo with no motion file', () => {
    expect(
      mountUi(MotionPlayer, { photo: photo([{ role: 'raw' }]) }).innerHTML,
    ).not.toContain('motion-player');
  });

  it('does not play from a hover or a press when less motion was asked for, but the Live button still plays', () => {
    vi.stubGlobal('matchMedia', () => ({ matches: true }));
    const el = mountUi(MotionPlayer, { photo: photo() });
    pointer(el, 'pointerenter', 'mouse');
    pointer(el, 'pointerdown', 'touch');
    expect(video(el)).toBeNull();
    pointer(el, 'pointerup', 'touch');
    toggle(el).click();
    flushSync();
    expect(video(el)).not.toBeNull();
  });

  it('turns hover and press off with Live off, and the choice holds for the next photo', () => {
    const el = mountUi(MotionPlayer, { photo: photo() });
    expect(off(el).getAttribute('aria-pressed')).toBe('false');
    off(el).click();
    flushSync();
    expect(off(el).getAttribute('aria-pressed')).toBe('true');
    expect(livePlayback.on).toBe(false);
    pointer(el, 'pointerenter', 'mouse');
    pointer(el, 'pointerdown', 'touch');
    expect(video(el)).toBeNull();
    toggle(el).click();
    flushSync();
    expect(video(el)).not.toBeNull();
    off(el).click();
    flushSync();
    expect(livePlayback.on).toBe(true);
  });

  it('stops a clip the hover already started when Live is turned off under the pointer', () => {
    // The button sits inside the picture, so reaching it is a hover: the clip is already playing.
    const el = mountUi(MotionPlayer, { photo: photo() });
    pointer(el, 'pointerenter', 'mouse');
    expect(video(el)).not.toBeNull();
    off(el).click();
    flushSync();
    expect(video(el)).toBeNull();
  });
});
