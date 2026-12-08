import { describe, expect, it } from 'vitest';
import type { PhotoHint } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';
import PhoneHints from './PhoneHints.svelte';

const text: PhotoHint = {
  kind: 'text',
  label: 'Text read by your iPhone',
  device: 'Anna iPhone',
  model: 'vision-ocr-2',
  at: '2026-12-01T10:00:00Z',
  payload: {
    lines: [
      { text: 'Rua Augusta', box: [0, 0, 1, 1], confidence: 0.9 },
      { text: 'Open', box: [0, 0, 1, 1], confidence: 0.8 },
    ],
  },
};
const labels: PhotoHint = {
  kind: 'labels',
  label: 'Labels from your iPhone',
  device: 'Anna iPhone',
  model: 'classifier-1',
  at: '2026-12-01T10:00:00Z',
  payload: {
    labels: [
      { label: 'beach', confidence: 0.93 },
      { label: 'sunset', confidence: 0.7 },
    ],
  },
};
const score: PhotoHint = {
  kind: 'quality',
  label: 'Photo quality from your iPhone',
  device: null,
  model: 'iqa-1',
  at: '2026-12-01T10:00:00Z',
  payload: { name: 'quality', value: 0.82 },
};

describe('the phone hints section', () => {
  it('draws nothing without hints', () => {
    const el = mountUi(PhoneHints, { hints: [] });
    expect(el.querySelector('[data-testid=phone-hints]')).toBeNull();
  });

  it('is headed From your phone and is collapsed until opened', () => {
    const el = mountUi(PhoneHints, { hints: [text] });
    const box = el.querySelector<HTMLDetailsElement>('[data-testid=phone-hints]')!;
    expect(box.open).toBe(false);
    expect(box.querySelector('summary')?.textContent).toContain('From your phone');
  });

  it('shows text as text, labels as chips and a score as served words with the device', () => {
    const el = mountUi(PhoneHints, { hints: [text, labels, score] });
    const rows = [...el.querySelectorAll('[data-testid=phone-hint]')];
    expect(rows).toHaveLength(3);
    expect(rows[0].textContent).toContain('Text read by your iPhone');
    expect(rows[0].textContent).toContain('Anna iPhone');
    expect(rows[0].querySelector('[data-testid=phone-hint-text]')?.textContent).toContain(
      'Rua Augusta',
    );
    expect(
      [...rows[1].querySelectorAll('[data-testid=phone-hint-chip]')].map((c) =>
        c.textContent?.trim(),
      ),
    ).toEqual(['beach', 'sunset']);
    expect(rows[2].textContent).toContain('Photo quality from your iPhone');
    expect(
      rows[2].querySelector('[data-testid=phone-hint-score]')?.textContent,
    ).toContain('0.82');
  });
});
