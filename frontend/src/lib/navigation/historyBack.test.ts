import { beforeEach, describe, expect, it, vi } from 'vitest';

async function fresh() {
  vi.resetModules();
  return import('$lib/navigation/historyBack');
}

function click(init: MouseEventInit = {}): MouseEvent {
  return new MouseEvent('click', { button: 0, cancelable: true, ...init });
}

describe('backClick', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('keeps the link when the page was opened directly (no page of the app before it)', async () => {
    const { backClick } = await fresh();
    const back = vi.spyOn(history, 'back').mockImplementation(() => {});
    const e = click();
    backClick(e);
    expect(e.defaultPrevented).toBe(false);
    expect(back).not.toHaveBeenCalled();
  });

  it('does what browser Back does once the app has navigated', async () => {
    const { backClick, noteNavigation } = await fresh();
    const back = vi.spyOn(history, 'back').mockImplementation(() => {});
    noteNavigation({ url: new URL('http://x/p/a/library') });
    const e = click();
    backClick(e);
    expect(e.defaultPrevented).toBe(true);
    expect(back).toHaveBeenCalledOnce();
  });

  it('leaves a modified click (new tab) to the link', async () => {
    const { backClick, noteNavigation } = await fresh();
    const back = vi.spyOn(history, 'back').mockImplementation(() => {});
    noteNavigation({ url: new URL('http://x/p/a/library') });
    for (const init of [
      { ctrlKey: true },
      { metaKey: true },
      { shiftKey: true },
      { button: 1 },
    ]) {
      const e = click(init);
      backClick(e);
      expect(e.defaultPrevented).toBe(false);
    }
    expect(back).not.toHaveBeenCalled();
  });

  it('a first load (no page before) does not count as a navigation', async () => {
    const { backClick, noteNavigation } = await fresh();
    const back = vi.spyOn(history, 'back').mockImplementation(() => {});
    noteNavigation(null);
    backClick(click());
    expect(back).not.toHaveBeenCalled();
  });
});
