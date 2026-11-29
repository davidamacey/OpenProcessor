import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import type { ObjectRow } from '$lib/editor/editorController.svelte';
import type { DetectorView } from '$lib/types_images';
import ObjectList from './ObjectList.svelte';

let target: HTMLDivElement;
let instance: Record<string, unknown> | undefined;

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
});

const row = (over: Partial<ObjectRow> = {}): ObjectRow => ({
  cropId: 'c1',
  name: 'widget',
  tone: 'validated',
  detectorId: null,
  className: 'widget',
  lockLabel: null,
  locked: false,
  deleted: false,
  regionCount: 0,
  ...over,
});

function render(
  rows: ObjectRow[],
  selectedCropId: string | null = null,
  detectors: DetectorView[] = [],
) {
  const calls = { onselect: vi.fn(), onclass: vi.fn(), ondelete: vi.fn() };
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(ObjectList, {
    target,
    props: { rows, selectedCropId, detectors, ...calls },
  });
  flushSync();
  return calls;
}

describe('ObjectList', () => {
  it('lists the served labels in the served order', () => {
    render([
      row({ cropId: 'a', name: 'widget 1' }),
      row({ cropId: 'b', name: 'widget 2' }),
    ]);
    expect(
      [...target.querySelectorAll('li[data-crop-id]')].map((l) => l.textContent?.trim()),
    ).toEqual(['widget 1', 'widget 2']);
  });

  it('says so when there are no objects', () => {
    render([]);
    expect(target.querySelector('[data-testid="object-list-empty"]')).not.toBeNull();
  });

  it('a click selects the row', () => {
    const c = render([row({ cropId: 'a' }), row({ cropId: 'b', name: 'bus' })]);
    (target.querySelector('li[data-crop-id="b"] button') as HTMLElement).click();
    expect(c.onselect).toHaveBeenCalledWith('b');
  });

  it('shows the lock glyph with the served words only on a locked row', () => {
    render([
      row({ cropId: 'a', locked: true, lockLabel: 'Placed by a person' }),
      row({ cropId: 'b' }),
    ]);
    const locks = target.querySelectorAll('[data-testid="object-locked"]');
    expect(locks).toHaveLength(1);
    expect(locks[0].getAttribute('title')).toBe('Placed by a person');
    // The reason is the visible word, not an unexplained "Locked".
    expect(locks[0].textContent?.trim()).toBe('Placed by a person');
  });

  it('marks a deleted object and offers no actions on it', () => {
    render([row({ deleted: true })], 'c1');
    expect(target.querySelector('[data-testid="object-deleted"]')).not.toBeNull();
    expect(target.textContent).not.toContain('Change class');
  });

  it('the rows are one choice in a group: the chosen one is pressed, the others are not', () => {
    render(
      [row({ cropId: 'a', name: 'widget 1' }), row({ cropId: 'b', name: 'widget 2' })],
      'b',
    );
    const group = target.querySelector('[role="group"]')!;
    const pressed = [...group.querySelectorAll('li[data-crop-id] > button')].map((b) =>
      b.getAttribute('aria-pressed'),
    );
    expect(pressed).toEqual(['false', 'true']);
  });

  it('the selected row offers change class and delete', () => {
    const c = render([row()], 'c1');
    const buttons = [...target.querySelectorAll('li button')] as HTMLElement[];
    buttons.find((b) => b.textContent?.includes('Change class'))!.click();
    buttons.find((b) => b.textContent?.includes('Delete'))!.click();
    expect(c.onclass).toHaveBeenCalledWith('c1');
    expect(c.ondelete).toHaveBeenCalledWith('c1');
  });

  it('keeps every button a 24 px pointer target (WCAG 2.2, 2.5.8)', () => {
    render([row()], 'c1');
    const buttons = [...target.querySelectorAll('li button')];
    expect(buttons).toHaveLength(3);
    for (const b of buttons) expect(b.classList.contains('min-h-6')).toBe(true);
  });

  it('registers no keydown listener on window', () => {
    const add = vi.spyOn(window, 'addEventListener');
    render([row()]);
    expect(add.mock.calls.filter(([t]) => t === 'keydown')).toEqual([]);
    add.mockRestore();
  });

  it('rings a row in the colour of the detector that found its box', () => {
    const detectors = [
      { id: 'a@1', name: 'a', version: '1', label: 'a (1)', n_boxes: 1 },
      { id: 'b', name: 'b', version: null, label: 'b', n_boxes: 1 },
    ];
    render(
      [row({ cropId: 'x', detectorId: 'b' }), row({ cropId: 'y', detectorId: null })],
      null,
      detectors,
    );
    const mark = (id: string) =>
      target.querySelector(`li[data-crop-id="${id}"] button span`)!.className;
    expect(mark('x')).toContain('outline-detector-2');
    expect(mark('y')).not.toContain('outline-detector');
  });

  it('names the list and says what the square colour means', () => {
    render([
      row({ cropId: 'a', tone: 'validated' }),
      row({ cropId: 'b', tone: 'machine' }),
    ]);
    expect(
      target.querySelector('[data-testid="object-list-title"]')?.textContent,
    ).toContain('Objects in this photo (2)');
    const help =
      target.querySelector('[data-testid="object-list-help"]')?.textContent ?? '';
    expect(help).toContain('checked by a person');
    expect(help).toContain('labelled by the machine');
    expect(
      target.querySelector('li[data-crop-id="b"] button')?.getAttribute('title'),
    ).toBe('Labelled by the machine, not checked yet');
  });
});
