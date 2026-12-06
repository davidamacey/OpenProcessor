import { flushSync } from 'svelte';
import { describe, expect, it, vi } from 'vitest';
import AskToggle from '$lib/components/library/search/AskToggle.svelte';
import UnderstoodChips from '$lib/components/library/search/UnderstoodChips.svelte';
import type { QueryChip, Understood } from '$contracts/ts/libraryWire';
import { mountUi } from '$lib/test/mountUi';

function chip(
  over: Partial<QueryChip> & Pick<QueryChip, 'chip_id' | 'kind' | 'label'>,
): QueryChip {
  return {
    typed: over.label,
    filter: {} as QueryChip['filter'],
    source: 'parser',
    applied: true,
    alternatives: [],
    ...over,
  };
}

function understood(chips: QueryChip[], over: Partial<Understood> = {}): Understood {
  return {
    sentence: 'x',
    chips,
    words: null,
    query: null,
    filter: {} as Understood['filter'],
    unsure: false,
    note: null,
    language: 'en',
    ...over,
  };
}

const noop = () => {};
const handlers = { onremove: noop, onpick: noop, onopenrule: noop, onapply: noop };

const rows = (host: HTMLElement) => [
  ...host.querySelectorAll<HTMLElement>('[data-testid=understood-chip]'),
];

describe('UnderstoodChips', () => {
  it("draws a question's own chips (favorite, text, video, color) with icons of their own", () => {
    const kinds = ['meaning', 'favourite', 'text', 'media', 'colour'];
    const host = mountUi(UnderstoodChips, {
      understood: understood(
        kinds.map((kind) =>
          chip({ chip_id: `${kind}:1`, kind, label: `Served ${kind}` }),
        ),
      ),
      ...handlers,
    });
    const shapes = rows(host).map((row) => row.querySelector('svg')?.innerHTML ?? '');
    // the meaning chip draws the search glass, the fallback of a kind with no icon
    expect(new Set(shapes).size).toBe(kinds.length);
  });

  it('draws one chip per served chip with its served label and an icon of its kind', () => {
    const kinds = [
      'person',
      'place',
      'date',
      'camera',
      'album',
      'keyword',
      'class',
      'meaning',
      'rule',
    ];
    const host = mountUi(UnderstoodChips, {
      understood: understood(
        kinds.map((kind) =>
          chip({ chip_id: `${kind}:1`, kind, label: `Served ${kind}` }),
        ),
      ),
      ...handlers,
    });
    const chips = rows(host);
    expect(chips).toHaveLength(kinds.length);
    kinds.forEach((kind, i) => {
      expect(chips[i]!.textContent).toContain(`Served ${kind}`);
      expect(chips[i]!.dataset.kind).toBe(kind);
      expect(chips[i]!.querySelector('svg')).not.toBeNull();
    });
  });

  it('offers a chip that is not applied, named for what tapping it does, and applies it on a tap', () => {
    const onapply = vi.fn();
    const cat = chip({
      chip_id: 'class:cat',
      kind: 'class',
      label: 'Cat',
      applied: false,
      filter: { class_name: ['cat'] } as QueryChip['filter'],
    });
    const place = chip({ chip_id: 'place:IT', kind: 'place', label: 'Italy' });
    const host = mountUi(UnderstoodChips, {
      understood: understood([cat, place]),
      ...handlers,
      onapply,
    });
    const [offered, applied] = rows(host);
    expect(offered!.dataset.applied).toBe('false');
    expect(applied!.dataset.applied).toBe('true');
    const button = offered!.querySelector<HTMLButtonElement>(
      '[data-testid=understood-apply]',
    )!;
    expect(button.getAttribute('aria-label')).toBe(
      'Only photos with Cat — tap to filter',
    );
    expect(button.getAttribute('title')).toBe('Only photos with Cat — tap to filter');
    expect(button.querySelector('svg')).not.toBeNull();
    expect(applied!.querySelector('[data-testid=understood-apply]')).toBeNull();
    button.click();
    expect(onapply).toHaveBeenCalledWith(cat);
  });

  it('a meaning chip has no terms to apply: it is drawn as before, with no apply button', () => {
    const sunset = chip({
      chip_id: 'meaning:sunset',
      kind: 'meaning',
      label: 'Sunset',
      applied: false,
    });
    const host = mountUi(UnderstoodChips, {
      understood: understood([sunset]),
      ...handlers,
    });
    expect(rows(host)[0]!.querySelector('[data-testid=understood-apply]')).toBeNull();
  });

  it('marks a chip the model read with the served model name, and a rule chip as one chip', () => {
    const host = mountUi(UnderstoodChips, {
      understood: understood([
        chip({
          chip_id: 'keyword:pizza',
          kind: 'keyword',
          label: 'pizza',
          source: 'model',
        }),
        chip({ chip_id: 'place:IT', kind: 'place', label: 'Italy' }),
      ]),
      modelLabel: 'Served Model 4B',
      ...handlers,
    });
    const [model, parser] = rows(host);
    expect(model!.querySelector('[data-testid=chip-model-mark]')!.textContent).toContain(
      'Served Model 4B',
    );
    expect(parser!.querySelector('[data-testid=chip-model-mark]')).toBeNull();
  });

  it('removing a chip hands the chip up, by its button and by Delete or Backspace', () => {
    const onremove = vi.fn();
    const a = chip({ chip_id: 'place:IT', kind: 'place', label: 'Italy' });
    const b = chip({ chip_id: 'date:2019', kind: 'date', label: '2019' });
    const host = mountUi(UnderstoodChips, {
      understood: understood([a, b]),
      ...handlers,
      onremove,
    });
    const buttons = host.querySelectorAll<HTMLButtonElement>(
      'button[aria-label^="Remove "]',
    );
    expect(buttons[0]!.getAttribute('aria-label')).toBe('Remove Italy');
    buttons[0]!.click();
    expect(onremove).toHaveBeenLastCalledWith(a);
    buttons[1]!.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'Delete', bubbles: true }),
    );
    expect(onremove).toHaveBeenLastCalledWith(b);
    buttons[1]!.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'Backspace', bubbles: true }),
    );
    expect(onremove).toHaveBeenCalledTimes(3);
  });

  it('a chip with other readings opens a menu of the served labels and picks one by its id', () => {
    const onpick = vi.fn();
    const paris = chip({
      chip_id: 'place:paris',
      kind: 'place',
      label: 'Paris, the city',
      alternatives: [{ chip_id: 'person:paris', label: 'Paris, the person' }],
    });
    const host = mountUi(UnderstoodChips, {
      understood: understood([paris]),
      ...handlers,
      onpick,
    });
    const trigger = host.querySelector<HTMLButtonElement>(
      'button[aria-label="Other readings of Paris, the city"]',
    )!;
    trigger.click();
    flushSync();
    const items = host.querySelectorAll<HTMLButtonElement>('[role=menuitem]');
    expect([...items].map((i) => i.textContent!.trim())).toEqual(['Paris, the person']);
    items[0]!.click();
    expect(onpick).toHaveBeenCalledWith(paris, 'person:paris');
  });

  it('a rule chip is opened by its label and removed like any other', () => {
    const onopenrule = vi.fn();
    const rule = chip({
      chip_id: 'rule:abc',
      kind: 'rule',
      label: 'Advanced rule: not beach',
    });
    const host = mountUi(UnderstoodChips, {
      understood: understood([rule]),
      ...handlers,
      onopenrule,
    });
    host.querySelector<HTMLButtonElement>('[data-testid=understood-rule-open]')!.click();
    expect(onopenrule).toHaveBeenCalledWith(rule);
    expect(
      host.querySelector('button[aria-label="Remove Advanced rule: not beach"]'),
    ).not.toBeNull();
  });

  it('says the words the search really uses, unless there are none or they are the whole sentence', () => {
    const italy = chip({ chip_id: 'place:IT', kind: 'place', label: 'Italy' });
    const line = (over: Partial<Understood>) =>
      mountUi(UnderstoodChips, {
        understood: understood([italy], { sentence: 'pizza in Italy', ...over }),
        ...handlers,
      }).querySelector('[data-testid=understood-words]');
    // the leftover `words` is not what is searched: `query` is
    expect(line({ words: null, query: 'pizza' })!.textContent).toContain(
      'Also searching for: pizza',
    );
    expect(line({ words: 'pizza', query: null })).toBeNull();
    expect(line({ words: 'pizza', query: ' pizza in Italy ' })).toBeNull();
    const unsure = mountUi(UnderstoodChips, {
      understood: understood([], {
        sentence: 'xyzzy',
        query: 'xyzzy',
        unsure: true,
        note: 'Searched as typed.',
      }),
      ...handlers,
    });
    expect(unsure.querySelector('[data-testid=understood-words]')).toBeNull();
    expect(unsure.querySelector('[data-testid=understood-note]')!.textContent).toContain(
      'Searched as typed.',
    );
  });

  it('shows a busy state while the sentence is being read', () => {
    const host = mountUi(UnderstoodChips, {
      understood: null,
      busy: 'Reading your words',
      ...handlers,
    });
    const status = host.querySelector('[role=status]')!;
    expect(status.textContent).toContain('Reading your words');
    expect(rows(host)).toHaveLength(0);
  });
});

describe('AskToggle', () => {
  it('is absent when the served setting is off, or not served', () => {
    expect(
      mountUi(AskToggle, { questions: 'off', on: false, onchange: noop }).innerHTML,
    ).not.toContain('input');
    expect(
      mountUi(AskToggle, { questions: null, on: false, onchange: noop }).innerHTML,
    ).not.toContain('input');
  });

  it.each(['local', 'hosted_text_only'])(
    'is offered when questions is %s',
    (questions) => {
      const onchange = vi.fn();
      const host = mountUi(AskToggle, { questions, on: false, onchange });
      const box = host.querySelector<HTMLInputElement>('input[role=switch]')!;
      expect(host.textContent).toContain('Ask in your own words');
      box.click();
      expect(onchange).toHaveBeenCalledWith(true);
    },
  );
});
