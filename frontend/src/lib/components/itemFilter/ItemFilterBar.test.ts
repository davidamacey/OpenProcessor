/**
 * The shared filter bar: a control the route does not honour is absent, a
 * served spec replaces the local label / bounds / options, list values and
 * names have removable chips, the open-vocabulary pair appears only in the
 * Matching view, and a served refusal renders under the bar.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import ItemFilterBar from './ItemFilterBar.svelte';
import ServedFilterField from './ServedFilterField.svelte';
import { ItemFilterState } from '$lib/itemFilter/itemFilterState.svelte';
import { classesStore } from '$stores/classes.svelte';
import type { ReviewFilterSpec } from '$lib/api_review';
import type { RegistryClass } from '$lib/types_classes';

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | null = null;
const prevClasses = classesStore.classes;

function cls(id: number, name: string, deprecated = false): RegistryClass {
  return {
    id,
    name,
    deprecated,
    group: null,
    count: 0,
    validated_count: 0,
  } as RegistryClass;
}

beforeEach(() => {
  classesStore.classes = [cls(1, 'widget'), cls(2, 'gadget'), cls(3, 'old', true)];
  target = document.createElement('div');
  document.body.appendChild(target);
});
afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  target.remove();
  classesStore.classes = prevClasses;
});

const openMore = (): void => {
  q('[data-testid="item-filter-more-toggle"]')?.click();
  flushSync();
};
const q = (sel: string) => target.querySelector<HTMLElement>(sel);
const has = (param: string) => q(`[data-testid="served-filter-${param}"]`) != null;

describe('ItemFilterBar', () => {
  it('draws every shared control by default, without the open-vocabulary pair', () => {
    instance = mount(ItemFilterBar, { target, props: { state: new ItemFilterState() } });
    flushSync();
    openMore();
    for (const p of [
      'class_name',
      'exclude_class_name',
      'conf_min',
      'conf_max',
      'min_area',
      'max_area',
      'max_rank',
      'origin',
      'embedding_state',
      'review_status',
    ]) {
      expect(has(p), p).toBe(true);
    }
    expect(has('open_vocab_set')).toBe(false);
    expect(has('source_prompt')).toBe(false);
  });

  it('draws the pose control only in the Matching view and writes it to the state', () => {
    const state = new ItemFilterState();
    instance = mount(ItemFilterBar, { target, props: { state } });
    flushSync();
    openMore();
    expect(has('has_pose')).toBe(false);
    unmount(instance);
    instance = mount(ItemFilterBar, { target, props: { state, showCropsOnly: true } });
    flushSync();
    openMore();
    const select = q(
      '[data-testid="served-filter-has_pose"] select',
    ) as HTMLSelectElement;
    select.value = 'true';
    select.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    expect(state.hasPose).toBe(true);
    expect(q('[data-testid="item-filter-chip"]')?.textContent).toContain('With pose');
  });

  it('draws the capture days in More filters, writes them to the state, and hides them when the route does not honor them', () => {
    const state = new ItemFilterState();
    instance = mount(ItemFilterBar, { target, props: { state } });
    flushSync();
    openMore();
    const input = q('[data-testid="served-filter-taken_from"] input') as HTMLInputElement;
    input.value = '2024-03-05';
    input.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    expect(state.takenFrom).toBe('2024-03-05');
    unmount(instance);
    instance = mount(ItemFilterBar, {
      target,
      props: { state, visible: (p: string) => !p.startsWith('taken_') },
    });
    flushSync();
    openMore();
    expect(has('taken_from')).toBe(false);
    expect(has('taken_to')).toBe(false);
  });

  it('only the class control is inline; the rest sit in a More filters popover that counts the active ones', () => {
    const state = new ItemFilterState();
    instance = mount(ItemFilterBar, { target, props: { state } });
    flushSync();
    const toggle = q('[data-testid="item-filter-more-toggle"]') as HTMLButtonElement;
    expect(toggle.textContent).toContain('More filters');
    expect(q('[data-testid="served-filter-origin"]')).toBeNull();
    openMore();
    const more = q('[data-testid="item-filter-more"]')!;
    expect(more.querySelector('[data-testid="served-filter-origin"]')).not.toBeNull();
    expect(more.querySelector('[data-testid="served-filter-class_name"]')).toBeNull();
    expect(q('[data-testid="served-filter-class_name"]')).not.toBeNull();
    state.origin = ['sam3'];
    flushSync();
    expect(toggle.textContent).toContain('More filters (1)');
  });

  it('showCropsOnly adds the set and prompt text controls', () => {
    instance = mount(ItemFilterBar, {
      target,
      props: { state: new ItemFilterState(), showCropsOnly: true },
    });
    flushSync();
    expect(has('open_vocab_set')).toBe(true);
    expect(has('source_prompt')).toBe(true);
  });

  it('a param the route does not honor is absent, not disabled', () => {
    instance = mount(ItemFilterBar, {
      target,
      props: {
        state: new ItemFilterState(),
        visible: (p: string) => p !== 'origin' && p !== 'conf_min',
      },
    });
    flushSync();
    openMore();
    expect(has('origin')).toBe(false);
    expect(has('conf_min')).toBe(false);
    expect(has('conf_max')).toBe(true);
    expect(target.querySelectorAll('[disabled]')).toHaveLength(0);
  });

  it('a served spec replaces the local label, bounds and help text', () => {
    const served: ReviewFilterSpec[] = [
      {
        param: 'conf_min',
        kind: 'number',
        label: 'Served min confidence',
        options: [],
        min: 0.1,
        max: 0.9,
        description: 'Served help',
        default: null,
        allows_unset: true,
      },
    ];
    instance = mount(ItemFilterBar, {
      target,
      props: { state: new ItemFilterState(), served },
    });
    flushSync();
    openMore();
    const field = q('[data-testid="served-filter-conf_min"]')!;
    expect(field.textContent).toContain('Served min confidence');
    expect(field.getAttribute('title')).toBe('Served help');
    const input = field.querySelector('input')!;
    expect(input.min).toBe('0.1');
    expect(input.max).toBe('0.9');
  });

  it('class names get a removable chip and an add-a-class select over live classes', () => {
    const state = new ItemFilterState();
    state.classNames = ['widget'];
    const onchange = vi.fn();
    instance = mount(ItemFilterBar, { target, props: { state, onchange } });
    flushSync();
    const chip = q('[data-testid="item-filter-chip"]')!;
    expect(chip.textContent).toContain('widget');
    const options = [
      ...q('[data-testid="served-filter-class_name"] select')!.querySelectorAll('option'),
    ].map((o) => o.value);
    // already chosen and deprecated classes are not offered again
    expect(options).toEqual(['', 'gadget']);
    chip.click();
    flushSync();
    expect(state.classNames).toEqual([]);
    expect(onchange).toHaveBeenCalled();
  });

  it('toggling an origin chip writes the state and Clear filters empties it', () => {
    const state = new ItemFilterState();
    instance = mount(ItemFilterBar, { target, props: { state } });
    flushSync();
    openMore();
    const buttons = [
      ...q('[data-testid="served-filter-origin"]')!.querySelectorAll('button'),
    ];
    buttons.find((b) => b.textContent?.includes('Sam3'))!.click();
    flushSync();
    expect(state.origin).toEqual(['sam3']);
    q('[data-testid="item-filter-clear"]')!.click();
    flushSync();
    expect(state.isEmpty).toBe(true);
    expect(q('[data-testid="item-filter-clear"]')).toBeNull();
  });

  it('a URL-seeded open-vocabulary set shows as a removable chip', () => {
    const state = new ItemFilterState();
    state.openVocabSet = 'tags';
    instance = mount(ItemFilterBar, { target, props: { state, showCropsOnly: true } });
    flushSync();
    const chip = q('[data-testid="item-filter-chip"]')!;
    expect(chip.textContent).toContain('tags');
    chip.click();
    flushSync();
    expect(state.openVocabSet).toBeNull();
  });

  it("shows the server's refusal under the bar", () => {
    instance = mount(ItemFilterBar, {
      target,
      props: { state: new ItemFilterState(), error: 'conf_min must be <= conf_max' },
    });
    flushSync();
    expect(q('[data-testid="item-filter-error"]')!.textContent).toContain(
      'conf_min must be <= conf_max',
    );
  });
});

describe('ServedFilterField kinds', () => {
  const base = {
    options: [],
    min: null,
    max: null,
    description: '',
    default: null,
    allows_unset: true,
  };
  function field(
    spec: Partial<ReviewFilterSpec> & Pick<ReviewFilterSpec, 'param' | 'kind'>,
    value: string | string[] = '',
    servedDefault: string | null = null,
  ) {
    const onchange = vi.fn();
    instance = mount(ServedFilterField, {
      target,
      props: { spec: { ...base, label: 'L', ...spec }, value, onchange, servedDefault },
    });
    flushSync();
    return onchange;
  }

  it('enum: a served Any option is selected when nothing is chosen and the default is null', () => {
    field({
      param: 'p',
      kind: 'enum',
      default: null,
      allows_unset: true,
      options: [
        { value: '', label: 'Any' },
        { value: 'a', label: 'Alpha' },
      ],
    });
    const sel = target.querySelector('select')!;
    expect([...sel.options].map((o) => o.textContent?.trim())).toEqual(['Any', 'Alpha']);
    expect(sel.value).toBe('');
  });

  it('enum: a select of the served options, changes emit the value', () => {
    const onchange = field({
      param: 'p',
      kind: 'enum',
      options: [
        { value: 'a', label: 'Alpha' },
        { value: 'b', label: 'Beta' },
      ],
    });
    const sel = target.querySelector('select')!;
    // Only the served options: no option is invented (the backend serves an
    // explicit Any option when an unset state exists).
    expect([...sel.options].map((o) => o.textContent?.trim())).toEqual(['Alpha', 'Beta']);
    sel.value = 'b';
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    expect(onchange).toHaveBeenCalledWith('p', 'b');
  });

  it('enum: with nothing chosen it shows the served Any option, not the first real one', () => {
    field({
      param: 'p',
      kind: 'enum',
      allows_unset: true,
      options: [
        { value: '', label: 'Any' },
        { value: 'a', label: 'Alpha' },
      ],
    });
    expect(target.querySelector('select')!.value).toBe('');
  });

  it('enum: with nothing chosen it shows the served default', () => {
    field({
      param: 'p',
      kind: 'enum',
      default: 'b',
      allows_unset: false,
      options: [
        { value: 'a', label: 'Alpha' },
        { value: 'b', label: 'Beta' },
      ],
    });
    expect(target.querySelector('select')!.value).toBe('b');
  });

  it('multi_enum: toggles add and remove', () => {
    const onchange = field(
      {
        param: 'p',
        kind: 'multi_enum',
        options: [
          { value: 'a', label: 'Alpha' },
          { value: 'b', label: 'Beta' },
        ],
      },
      ['a'],
    );
    const [a, b] = [...target.querySelectorAll('button')];
    expect(a!.getAttribute('aria-pressed')).toBe('true');
    b!.click();
    expect(onchange).toHaveBeenLastCalledWith('p', ['a', 'b']);
    a!.click();
    expect(onchange).toHaveBeenLastCalledWith('p', []);
  });

  it('bool: any / yes / no emits true / false / empty', () => {
    const onchange = field({ param: 'p', kind: 'bool' });
    const sel = target.querySelector('select')!;
    expect([...sel.options].map((o) => o.value)).toEqual(['', 'true', 'false']);
    sel.value = 'false';
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    expect(onchange).toHaveBeenCalledWith('p', 'false');
  });

  it('integer / number: the served bounds, integer steps by one', () => {
    field({ param: 'p', kind: 'integer', min: 1, max: 9 });
    const input = target.querySelector('input')!;
    expect([input.min, input.max, input.step]).toEqual(['1', '9', '1']);
  });

  it('text: a text input', () => {
    const onchange = field({ param: 'p', kind: 'text' });
    const input = target.querySelector('input')!;
    expect(input.type).toBe('text');
    input.value = 'blue widget';
    input.dispatchEvent(new Event('change', { bubbles: true }));
    expect(onchange).toHaveBeenCalledWith('p', 'blue widget');
  });

  it('date: a date input that emits the ISO day', () => {
    const onchange = field({ param: 'taken_from', kind: 'date' });
    const input = target.querySelector('input')!;
    expect(input.type).toBe('date');
    input.value = '2024-03-05';
    input.dispatchEvent(new Event('change', { bubbles: true }));
    expect(onchange).toHaveBeenCalledWith('taken_from', '2024-03-05');
  });

  it('class_names: adds the picked class to the list', () => {
    const onchange = field({ param: 'p', kind: 'class_names' }, ['widget']);
    const sel = target.querySelector('select')!;
    sel.value = 'gadget';
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    expect(onchange).toHaveBeenCalledWith('p', ['widget', 'gadget']);
  });

  describe('ItemFilterBar chips', () => {
    it('draws a chip per entry even when a class name is listed twice', () => {
      const state = new ItemFilterState();
      state.classNames = ['widget', 'widget'];
      instance = mount(ItemFilterBar, { target, props: { state } });
      flushSync();
      expect(target.querySelectorAll('button.chip').length).toBeGreaterThanOrEqual(2);
      expect(target.textContent).toContain('widget');
    });
  });
});

describe('ItemFilterBar served-only filters (box and face)', () => {
  const spec = (over: Partial<ReviewFilterSpec>): ReviewFilterSpec => ({
    param: 'face_eyes',
    kind: 'enum',
    label: 'Eyes',
    options: [
      { value: '', label: 'Any' },
      { value: 'open', label: 'Open' },
      { value: 'closed', label: 'Closed' },
    ],
    min: null,
    max: null,
    description: '',
    default: null,
    allows_unset: true,
    ...over,
  });

  it('draws none of them when the route serves none', () => {
    instance = mount(ItemFilterBar, { target, props: { state: new ItemFilterState() } });
    flushSync();
    openMore();
    for (const p of [
      'face_eyes',
      'face_smiling',
      'min_face_sharpness',
      'min_box_sharpness',
    ]) {
      expect(has(p), p).toBe(false);
    }
  });

  it('draws what is served with the served options and sends and clears the key', () => {
    const state = new ItemFilterState();
    const served = [
      spec({}),
      spec({
        param: 'min_face_sharpness',
        kind: 'number',
        label: 'Minimum face sharpness',
        options: [],
        min: 0,
      }),
    ];
    instance = mount(ItemFilterBar, { target, props: { state, served } });
    flushSync();
    openMore();
    expect(has('face_smiling')).toBe(false);
    const select = q(
      '[data-testid="served-filter-face_eyes"] select',
    ) as HTMLSelectElement;
    expect([...select.options].map((o) => o.value)).toEqual(['', 'open', 'closed']);
    select.value = 'closed';
    select.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    expect(state.toQuery()).toMatchObject({ face_eyes: 'closed' });
    select.value = '';
    select.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    expect(state.faceEyes).toBeNull();
    const num = q(
      '[data-testid="served-filter-min_face_sharpness"] input',
    ) as HTMLInputElement;
    num.value = '20';
    num.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
    expect(state.minFaceSharpness).toBe(20);
  });
});
