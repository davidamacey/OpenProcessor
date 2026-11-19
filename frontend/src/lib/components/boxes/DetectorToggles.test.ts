import { afterEach, describe, expect, it } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { detectorVisibilityStore } from '$stores/detectorVisibility.svelte';
import type { DetectorView } from '$lib/types_images';
import DetectorToggles from './DetectorToggles.svelte';

const one: DetectorView = {
  id: 'yolo@1',
  name: 'yolo',
  version: '1',
  label: 'yolo (1)',
  n_boxes: 3,
};
const two: DetectorView = {
  id: 'yolo@2',
  name: 'yolo',
  version: '2',
  label: 'yolo (2)',
  n_boxes: 1204,
};

let instance: Record<string, unknown> | undefined;
let target: HTMLDivElement;

function render(detectors: DetectorView[]): HTMLDivElement {
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(DetectorToggles, { target, props: { detectors } });
  flushSync();
  return target;
}

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
  detectorVisibilityStore.reset();
});

describe('DetectorToggles', () => {
  it('draws nothing for a photo with one detector, or none', () => {
    expect(render([one]).querySelector('[data-testid="detector-toggles"]')).toBeNull();
    unmount(instance!);
    instance = undefined;
    target.remove();
    expect(render([]).querySelector('[data-testid="detector-toggles"]')).toBeNull();
  });

  it('draws one switch per served detector with its served label and count', () => {
    const buttons = render([one, two]).querySelectorAll('button');
    expect(buttons).toHaveLength(2);
    expect(buttons[0]!.textContent).toContain('yolo (1)');
    expect(buttons[0]!.textContent).toContain('3');
    expect(buttons[1]!.textContent).toContain('yolo (2)');
    expect(buttons[1]!.textContent).toContain('1,204');
    expect(buttons[0]!.getAttribute('aria-pressed')).toBe('true');
  });

  it('switching one off records its served id and shows it as off', () => {
    const buttons = render([one, two]).querySelectorAll('button');
    buttons[1]!.click();
    flushSync();
    expect([...detectorVisibilityStore.hidden]).toEqual(['yolo@2']);
    expect(buttons[1]!.getAttribute('aria-pressed')).toBe('false');
    expect(buttons[0]!.getAttribute('aria-pressed')).toBe('true');
    expect(buttons[1]!.getAttribute('title')).toBe('Show the boxes yolo (2) found');
  });

  it('shows each switch in the colour its detector draws its boxes in', () => {
    const buttons = render([one, two]).querySelectorAll('button');
    const dot = (b: Element) => b.querySelector('[data-testid="detector-dot"]');
    expect(dot(buttons[0]!)!.className).toContain('bg-detector-1');
    expect(dot(buttons[1]!)!.className).toContain('bg-detector-2');
    expect(dot(buttons[0]!)!.getAttribute('aria-hidden')).toBe('true');
  });
});
