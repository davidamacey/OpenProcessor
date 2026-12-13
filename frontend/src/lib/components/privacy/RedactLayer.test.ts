/**
 * The blur and cover layer: one element per served box with its served style, a placeholder over
 * the whole picture while the server says the boxes are not all there, and a video span shown only
 * inside its times. The layer decides nothing: every box, style and time is served.
 */
import { describe, expect, it } from 'vitest';
import RedactLayer from '$components/privacy/RedactLayer.svelte';
import { mountUi } from '$lib/test/mountUi';

const box = (kind: string, style: string, at: number[]) => ({ kind, style, box: at });
const span = (style: string, t0_s: number, t1_s: number) => ({
  kind: 'face',
  style,
  t0_s,
  t1_s,
  box: [0.2, 0.1, 0.4, 0.5],
});
const els = (el: HTMLElement) => [
  ...el.querySelectorAll<HTMLElement>('[data-testid=redact-box]'),
];

describe('RedactLayer', () => {
  it('draws one element per served box, placed in percent of the picture', () => {
    const el = mountUi(RedactLayer, {
      boxes: [
        box('face', 'blur', [0.1, 0.2, 0.3, 0.6]),
        box('plate', 'cover', [0.5, 0.5, 0.9, 0.7]),
      ],
    });
    const drawn = els(el);
    expect(drawn).toHaveLength(2);
    expect(drawn[0]!.style.left).toBe('10%');
    expect(drawn[0]!.style.top).toBe('20%');
    expect(drawn[0]!.style.width).toBe('20%');
    expect(drawn[0]!.style.height).toBe('40%');
  });

  it('draws the served style: blur and cover differ, and an unknown style is covered', () => {
    const el = mountUi(RedactLayer, {
      boxes: [
        box('face', 'blur', [0, 0, 0.1, 0.1]),
        box('face', 'cover', [0, 0, 0.1, 0.1]),
        box('face', 'unheard-of', [0, 0, 0.1, 0.1]),
      ],
    });
    expect(els(el).map((e) => e.dataset.style)).toEqual(['blur', 'cover', 'cover']);
  });

  it('draws nothing for no boxes', () => {
    expect(els(mountUi(RedactLayer, { boxes: [] }))).toHaveLength(0);
  });

  it('covers the whole picture while the boxes are pending, and draws no single box', () => {
    const el = mountUi(RedactLayer, {
      boxes: [box('face', 'blur', [0.1, 0.1, 0.2, 0.2])],
      pending: true,
    });
    const pending = el.querySelector<HTMLElement>('[data-testid=redact-pending]');
    expect(pending).not.toBeNull();
    expect(pending!.classList.contains('inset-0')).toBe(true);
    expect(els(el)).toHaveLength(0);
  });

  it('shows a video span only inside its times', () => {
    const spans = [span('blur', 2, 4), span('cover', 4, 6)];
    const at = (time: number) =>
      els(mountUi(RedactLayer, { spans, time })).map((e) => e.dataset.style);
    expect(at(1.9)).toEqual([]);
    expect(at(2)).toEqual(['blur']);
    expect(at(3.99)).toEqual(['blur']);
    expect(at(4)).toEqual(['cover']);
    expect(at(6)).toEqual([]);
  });

  it('shows no span before the player has said the time', () => {
    expect(els(mountUi(RedactLayer, { spans: [span('blur', 0, 9)] }))).toHaveLength(0);
  });

  it('places the boxes in the picture, not the frame, when it is given the picture shape', () => {
    const el = mountUi(RedactLayer, {
      boxes: [box('face', 'blur', [0.1, 0.2, 0.3, 0.6])],
      aspect: 1.5,
    });
    const frame = el.querySelector<HTMLElement>('[data-testid=redact-picture]')!;
    expect(frame.style.aspectRatio).toContain('1.5');
    expect(frame.style.width).toContain('max(');
    expect(frame.contains(els(el)[0]!)).toBe(true);
  });

  it('fits a contained picture by the smaller side', () => {
    const el = mountUi(RedactLayer, {
      boxes: [box('face', 'blur', [0, 0, 0.1, 0.1])],
      aspect: 1.5,
      fit: 'contain',
    });
    expect(
      el.querySelector<HTMLElement>('[data-testid=redact-picture]')!.style.width,
    ).toContain('min(');
  });

  it('still covers the whole frame while pending, whatever the picture shape', () => {
    const el = mountUi(RedactLayer, { boxes: [], pending: true, aspect: 1.5 });
    expect(el.querySelector('[data-testid=redact-pending]')).not.toBeNull();
  });
});
