import { afterEach, describe, expect, it } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import ClassRegistryTable from './ClassRegistryTable.svelte';

const noop = async () => {};
let instance: ReturnType<typeof mount> | null = null;
let target: HTMLDivElement | null = null;

function render(allClasses: never[], activeRows: never[] = []): string {
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(ClassRegistryTable, {
    target,
    props: {
      allClasses,
      activeRows,
      groups: [],
      busy: false,
      testHeldOutByClass: new Map(),
      editingId: null,
      editName: '',
      startEdit: () => {},
      cancelEdit: () => {},
      commitRename: noop,
      changeGroup: noop,
      setHotkey: noop,
      deprecateClassAction: noop,
      mergeInto: () => {},
      onadd: () => {},
    },
  });
  flushSync();
  return target.textContent ?? '';
}

afterEach(() => {
  if (instance) unmount(instance);
  instance = null;
  target?.remove();
});

describe('ClassRegistryTable empty state', () => {
  it('a project with no classes says so instead of blaming a filter', () => {
    const text = render([]);
    expect(text).toContain('No classes yet');
    expect(text).not.toContain('match this filter');
  });

  it('the empty state offers the one next step, Add class', () => {
    render([]);
    const button = target!.querySelector('[data-testid="empty-state"] button');
    expect(button?.textContent).toContain('Add class');
  });
});

describe('ClassRegistryTable row controls are named for assistive tech', () => {
  it('names the group select, the hotkey input and the actions column', () => {
    const row = {
      id: 3,
      name: 'widget',
      display_name: 'Widget',
      group: 'tools',
      count: 1,
      validated_count: 0,
      hotkey_letter: null,
      added_at: '2026-10-01T00:00:00Z',
    } as never;
    render([row], [row]);
    expect(target!.querySelector('select')?.getAttribute('aria-label')).toBe(
      'Group for Widget',
    );
    expect(target!.querySelector('input')?.getAttribute('aria-label')).toBe(
      'Hotkey for Widget',
    );
    const headers = [...target!.querySelectorAll('th')];
    expect(headers.every((th) => (th.textContent ?? '').trim() !== '')).toBe(true);
  });
});

describe('ClassRegistryTable names a class by its words', () => {
  it('shows the served display name and keeps the id for copying', () => {
    const row = {
      id: 4,
      name: 'dining_table',
      display_name: 'Dining table',
      group: 'tools',
      count: 1,
      validated_count: 0,
      hotkey_letter: null,
      added_at: '2026-10-01T00:00:00Z',
    } as never;
    const text = render([row], [row]);
    expect(text).toContain('Dining table');
    expect(text).not.toContain('dining_table');
  });
});

describe('ClassRegistryTable at a glance', () => {
  const row = (id: number, name: string, validated: number, adequacy: string) =>
    ({
      id,
      name,
      display_name: name.charAt(0).toUpperCase() + name.slice(1),
      group: 'tools',
      count: 5,
      validated_count: validated,
      adequacy,
      hotkey_letter: null,
      added_at: '2026-10-01T00:00:00Z',
    }) as never;

  it('names each row menu for its class, so 41 rows are 41 different buttons', () => {
    const a = row(1, 'apple', 0, 'block');
    const b = row(2, 'banana', 0, 'block');
    render([a, b], [a, b]);
    const names = [...target!.querySelectorAll('[data-testid="class-row-1"] button')].map(
      (btn) => btn.getAttribute('aria-label'),
    );
    expect(names).toContain('More actions for Apple');
    expect(
      target!
        .querySelector('[data-testid="class-row-2"] button[aria-label^="More"]')
        ?.getAttribute('aria-label'),
    ).toBe('More actions for Banana');
  });

  it('a zero Validated count is a neutral chip; a count with a served tier keeps its tone', () => {
    const none = row(1, 'apple', 0, 'block');
    const some = row(2, 'banana', 7, 'warn');
    render([none, some], [none, some]);
    const chip = (id: number) =>
      target!.querySelector<HTMLElement>(
        `[data-testid="class-row-${id}"] span[title$="validated · ${id === 1 ? 'block' : 'warn'}"]`,
      )!;
    expect(chip(1).className).not.toContain('danger');
    expect(chip(1).className).toContain('text-fg-2');
    expect(chip(2).className).toContain('warn');
  });

  it('is a DataTable with an acts column, so a phone gets stacked rows, not a clipped table', () => {
    const a = row(1, 'apple', 3, 'ok');
    render([a], [a]);
    expect(target!.querySelector('[data-testid="data-table"]')).not.toBeNull();
    expect(target!.querySelector('table')!.className).toContain('@max-4xl:block');
  });
});
