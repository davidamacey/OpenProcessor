import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import IngestDropZone from './IngestDropZone.svelte';

let target: HTMLDivElement;
let instance: ReturnType<typeof mount> | undefined;

beforeEach(() => {
  target = document.createElement('div');
  document.body.appendChild(target);
});

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target.remove();
  vi.restoreAllMocks();
});

describe('IngestDropZone', () => {
  it('renders Choose files / Choose folder buttons', () => {
    instance = mount(IngestDropZone, {
      target,
      props: { acceptedExtensions: ['.jpg'], onselect: () => {} },
    });
    flushSync();
    const labels = [...target.querySelectorAll('button')].map((b) =>
      b.textContent?.trim(),
    );
    expect(labels).toContain('Choose files');
    expect(labels).toContain('Choose folder');
  });

  it('filters the file-input selection to accepted extensions before emitting', () => {
    const onselect = vi.fn();
    instance = mount(IngestDropZone, {
      target,
      props: { acceptedExtensions: ['.jpg'], onselect },
    });
    flushSync();
    const fileInput = target.querySelectorAll('input[type=file]')[0];
    expect(fileInput).toBeTruthy();
    const good = new File(['x'], 'a.jpg');
    const bad = new File(['x'], 'b.gif');
    Object.defineProperty(fileInput, 'files', {
      value: [good, bad],
      configurable: true,
    });
    fileInput?.dispatchEvent(new Event('change', { bubbles: true }));
    expect(onselect).toHaveBeenCalledTimes(1);
    const selected = onselect.mock.calls[0]![0] as { relPath: string }[];
    expect(selected.map((f) => f.relPath)).toEqual(['a.jpg']);
  });

  it('disables both buttons when disabled', () => {
    instance = mount(IngestDropZone, {
      target,
      props: { acceptedExtensions: ['.jpg'], onselect: () => {}, disabled: true },
    });
    flushSync();
    for (const b of target.querySelectorAll('button')) {
      expect((b as HTMLButtonElement).disabled).toBe(true);
    }
  });
});

describe('IngestDropZone files it cannot take', () => {
  function choose(names: string[]): void {
    const input = target.querySelectorAll('input[type=file]')[0]!;
    Object.defineProperty(input, 'files', {
      value: names.map((n) => new File(['x'], n)),
      configurable: true,
    });
    input.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
  }

  const notice = () => target.querySelector('[data-testid="ingest-left-out"]');

  function setup() {
    instance = mount(IngestDropZone, {
      target,
      props: { acceptedExtensions: ['.jpg'], onselect: () => {} },
    });
    flushSync();
  }

  it('says how many files were left out, and of which types', () => {
    setup();
    choose(['a.jpg', 'b.gif', 'notes.TXT']);
    expect(notice()?.textContent).toContain('2 files left out');
    expect(notice()?.textContent).toContain('.gif, .txt');
  });

  it('says so when nothing at all could be taken, and clears on the next choice', () => {
    setup();
    choose(['b.gif']);
    expect(notice()?.textContent).toContain('1 file left out');
    choose(['a.jpg']);
    expect(notice()).toBeNull();
  });

  it('counts the files of a drop too', async () => {
    setup();
    const items = ['a.jpg', 'b.gif', 'c.gif'].map((n) => ({
      getAsFile: () => new File(['x'], n),
    }));
    const drop = new Event('drop', { bubbles: true, cancelable: true });
    Object.defineProperty(drop, 'dataTransfer', { value: { items } });
    target.querySelector('[role="region"]')!.dispatchEvent(drop);
    await vi.waitFor(() => {
      flushSync();
      expect(notice()?.textContent).toContain('2 files left out');
    });
  });
});
