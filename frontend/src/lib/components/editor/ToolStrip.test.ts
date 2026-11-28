import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import { FALLBACK_KEYMAP } from '$lib/keymapFallback';
import { keymapStore } from '$stores/keymap.svelte';
import ToolStrip from './ToolStrip.svelte';

let target: HTMLDivElement;
let instance: Record<string, unknown> | undefined;

beforeEach(() => keymapStore.resetToFallback());
afterEach(() => {
  keymapStore.resetToFallback();
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
});

function render(over: Record<string, unknown> = {}) {
  const calls = {
    ontool: vi.fn(),
    onzoomin: vi.fn(),
    onzoomout: vi.fn(),
    onfit: vi.fn(),
    onactual: vi.fn(),
    onundo: vi.fn(),
    onredo: vi.fn(),
    onlabels: vi.fn(),
  };
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(ToolStrip, {
    target,
    props: {
      tool: 'select',
      sticky: false,
      labels: true,
      zoomPercent: 100,
      canUndo: false,
      canRedo: false,
      undoLabel: null,
      redoLabel: null,
      ...calls,
      ...over,
    },
  });
  flushSync();
  return calls;
}

const btn = (id: string) =>
  target.querySelector(`[data-action="${id}"]`) as HTMLButtonElement;

describe('ToolStrip', () => {
  it('Fit and Zoom out say so and do nothing while the picture already fits', () => {
    const c = render({ fitted: true });
    for (const id of ['editor.zoom_fit', 'editor.zoom_out']) {
      expect(btn(id).getAttribute('aria-disabled')).toBe('true');
      expect(btn(id).disabled).toBe(false);
      expect(btn(id).title).toContain('already fits');
      btn(id).click();
    }
    expect(c.onfit).not.toHaveBeenCalled();
    expect(c.onzoomout).not.toHaveBeenCalled();
    expect(btn('editor.zoom_in').getAttribute('aria-disabled')).toBeNull();
  });

  it('Fit and Zoom out act once the picture is zoomed', () => {
    const c = render({ fitted: false });
    expect(btn('editor.zoom_fit').getAttribute('aria-disabled')).toBeNull();
    btn('editor.zoom_fit').click();
    btn('editor.zoom_out').click();
    expect(c.onfit).toHaveBeenCalledTimes(1);
    expect(c.onzoomout).toHaveBeenCalledTimes(1);
  });

  it('marks the active tool', () => {
    render({ tool: 'draw' });
    expect(btn('editor.tool_draw').getAttribute('aria-pressed')).toBe('true');
    expect(btn('editor.tool_select').getAttribute('aria-pressed')).toBe('false');
  });

  it('tells the sticky draw tool from the single one', () => {
    render({ tool: 'draw', sticky: true });
    expect(btn('editor.tool_draw_sticky').getAttribute('aria-pressed')).toBe('true');
    expect(btn('editor.tool_draw').getAttribute('aria-pressed')).toBe('false');
  });

  it('its buttons call back', () => {
    const c = render({ canUndo: true, canRedo: true });
    btn('editor.tool_pan').click();
    expect(c.ontool).toHaveBeenCalledWith('pan');
    btn('editor.tool_draw_sticky').click();
    expect(c.ontool).toHaveBeenCalledWith('draw', true);
    btn('editor.zoom_in').click();
    btn('editor.zoom_out').click();
    btn('editor.zoom_fit').click();
    btn('editor.zoom_actual').click();
    btn('editor.undo').click();
    btn('editor.redo').click();
    btn('editor.labels').click();
    expect(c.onzoomin).toHaveBeenCalledOnce();
    expect(c.onzoomout).toHaveBeenCalledOnce();
    expect(c.onfit).toHaveBeenCalledOnce();
    expect(c.onactual).toHaveBeenCalledOnce();
    expect(c.onundo).toHaveBeenCalledOnce();
    expect(c.onredo).toHaveBeenCalledOnce();
    expect(c.onlabels).toHaveBeenCalledOnce();
  });

  it('turns undo and redo off, saying why, until there is something to undo or redo', () => {
    const c = render();
    for (const [id, reason] of [
      ['editor.undo', 'nothing to undo'],
      ['editor.redo', 'nothing to redo'],
    ]) {
      expect(btn(id).getAttribute('aria-disabled')).toBe('true');
      expect(btn(id).title).toContain(reason);
      btn(id).click();
    }
    expect(c.onundo).not.toHaveBeenCalled();
    expect(c.onredo).not.toHaveBeenCalled();
  });

  it('names what undo would undo, with its key', () => {
    render({ canUndo: true, undoLabel: 'Draw widget' });
    expect(btn('editor.undo').title).toBe(
      `Undo: Draw widget (${keymapStore.glyph('editor.undo')})`,
    );
  });

  it('shows the zoom as a percentage', () => {
    render({ zoomPercent: 62.4 });
    expect(btn('editor.zoom_actual').textContent?.trim()).toBe('62%');
  });

  it('prints the key the keymap serves, so a rebind changes the hint', () => {
    keymapStore.setDocument(
      {
        ...FALLBACK_KEYMAP,
        actions: FALLBACK_KEYMAP.actions.map((a) =>
          a.id === 'editor.tool_draw' ? { ...a, keys: ['x'] } : a,
        ),
      },
      'served',
    );
    render();
    expect(btn('editor.tool_draw').title).toBe('Draw a box (X)');
  });

  it('is three groups (tool, zoom, history) of icon buttons, with the percentage as text', () => {
    render({ zoomPercent: 100 });
    const groups = [...target.querySelectorAll('[role="group"]')];
    expect(groups.map((g) => g.getAttribute('aria-label'))).toEqual([
      'Tool',
      'Zoom',
      'History and labels',
    ]);
    expect(groups.map((g) => g.querySelectorAll('button').length)).toEqual([4, 4, 3]);
    // Every button but the zoom percentage draws an SVG icon; none draws a text glyph.
    const iconless = [...target.querySelectorAll('button')].filter(
      (b) => !b.querySelector('svg'),
    );
    expect(iconless.map((b) => b.getAttribute('data-action'))).toEqual([
      'editor.zoom_actual',
    ]);
    expect(btn('editor.tool_select').className).toContain('size-9');
  });
});
