/**
 * The deep-zoom stage: the served pyramid becomes OpenSeadragon's legacy pyramid, the viewport it
 * reports is the normalized one the compare panes share, a call moves the viewer in the same units,
 * and the overlay slot is the photo's rectangle on screen.
 */
import { createRawSnippet, flushSync } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { emit, viewers } from '$lib/test/fakeOpenSeadragon';

vi.mock(
  'openseadragon',
  async () => (await import('$lib/test/fakeOpenSeadragon')).default,
);
import DeepZoomStage from '$components/library/viewer/DeepZoomStage.svelte';

const LEVELS = [
  { url: '/p/preview', width: 1600, height: 1200 },
  { url: '/p/file?max_dim=4096', width: 4000, height: 3000 },
];

type Stage = {
  show: (vp: unknown) => void;
  fit: () => void;
  zoomBy: (f: number) => void;
  focus: (box: number[]) => void;
  showFocus: (box: number[]) => void;
};

async function open(props: Record<string, unknown> = {}) {
  const target = document.createElement('div');
  document.body.appendChild(target);
  const { mount, unmount } = await import('svelte');
  const instance = mount(DeepZoomStage, {
    target,
    props: {
      levels: LEVELS,
      width: 4000,
      height: 3000,
      label: 'A photo',
      ...props,
    },
  });
  const stage = instance as unknown as Stage;
  flushSync();
  await vi.waitFor(() => expect(viewers.length).toBeGreaterThan(0));
  flushSync();
  return {
    stage,
    viewer: viewers.at(-1)!,
    close: () => {
      unmount(instance);
      target.remove();
    },
  };
}

beforeEach(() => {
  viewers.length = 0;
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
  // The test window has no layout: the stage is 1000 by 750 px.
  Object.defineProperty(HTMLElement.prototype, 'clientWidth', {
    configurable: true,
    value: 1000,
  });
  Object.defineProperty(HTMLElement.prototype, 'clientHeight', {
    configurable: true,
    value: 750,
  });
});
afterEach(() => {
  vi.unstubAllGlobals();
  delete (HTMLElement.prototype as unknown as Record<string, unknown>).clientWidth;
  delete (HTMLElement.prototype as unknown as Record<string, unknown>).clientHeight;
});

describe('the stage', () => {
  it('opens the served levels as a legacy image pyramid, smallest first, with no built-in keys', async () => {
    const { viewer, close } = await open();
    expect(viewer.options.tileSources).toEqual({
      type: 'legacy-image-pyramid',
      levels: LEVELS,
    });
    expect(viewer.options.keyboardNavEnabled).toBe(false);
    expect(viewer.options.showNavigationControl).toBe(false);
    close();
  });

  it('opens one picture by its address for the edited version', async () => {
    const { viewer, close } = await open({ levels: [], imageUrl: '/p/edited' });
    expect(viewer.options.tileSources).toEqual({ type: 'image', url: '/p/edited' });
    close();
  });

  it('allows four device pixels per photo pixel even when the top level is smaller than the photo', async () => {
    const { viewer, close } = await open({
      levels: [{ url: '/p/file?max_dim=8192', width: 8192, height: 6144 }],
      width: 12288,
      height: 9216,
    });
    expect(viewer.options.maxZoomPixelRatio).toBeCloseTo(4 * 1.5);
    close();
  });

  it('destroys the viewer when it goes', async () => {
    const { viewer, close } = await open();
    close();
    expect(viewer.destroyed).toBe(true);
  });

  it('says when the first tile is in and which tile failed, once', async () => {
    const onload = vi.fn();
    const onerror = vi.fn();
    const { viewer, close } = await open({ onload, onerror });
    emit(viewer, 'tile-loaded');
    emit(viewer, 'tile-loaded');
    expect(onload).toHaveBeenCalledTimes(1);
    emit(viewer, 'tile-load-failed', { tile: { url: '/p/file?max_dim=4096' } });
    emit(viewer, 'tile-load-failed', { tile: { url: '/other' } });
    expect(onerror).toHaveBeenCalledExactlyOnceWith('/p/file?max_dim=4096');
    close();
  });
});

describe('the viewport', () => {
  it('is reported as the share of the photo and the zoom relative to fit', async () => {
    const onviewport = vi.fn();
    const { viewer, close } = await open({ onviewport });
    // OpenSeadragon zoom 1 shows the photo's width across the stage: at 1000 x 750 that is fit.
    emit(viewer, 'animation');
    expect(onviewport).toHaveBeenLastCalledWith({ cx: 0.5, cy: 0.5, rel: 1 }, 0.25);
    viewer.centre = { x: 0.25, y: 0.1875 };
    viewer.zoom = 4;
    emit(viewer, 'animation');
    const [vp, scale] = onviewport.mock.calls.at(-1)!;
    expect(vp.cx).toBeCloseTo(0.25);
    expect(vp.cy).toBeCloseTo(0.25);
    expect(vp.rel).toBeCloseTo(4);
    expect(scale).toBeCloseTo(1);
    close();
  });

  it('moves the viewer without telling onviewport when a pane is shown a viewport', async () => {
    const onviewport = vi.fn();
    const { stage, viewer, close } = await open({ onviewport });
    emit(viewer, 'animation');
    onviewport.mockClear();
    stage.show({ cx: 0.5, cy: 0.5, rel: 2 });
    expect(viewer.calls).toContainEqual(['zoomTo', 2, true]);
    expect(onviewport).not.toHaveBeenCalled();
    close();
  });

  it('zooms to true size on a box: 1 CSS pixel per photo pixel at pixel ratio 1', async () => {
    vi.stubGlobal('devicePixelRatio', 1);
    const { stage, viewer, close } = await open();
    stage.focus([0.4, 0.4, 0.6, 0.5]);
    // scale 1 on a 4000 px photo in a 1000 px stage is an OpenSeadragon zoom of 4.
    expect(viewer.calls).toContainEqual(['zoomTo', 4, false]);
    const pan = viewer.calls.find((c) => c[0] === 'panTo')!;
    expect(pan[1]).toBeCloseTo(0.5);
    expect(pan[2]).toBeCloseTo(0.45 * 0.75);
    close();
  });

  it('tells the person moved the picture on a gesture, not on a call', async () => {
    const ongesture = vi.fn();
    const { stage, viewer, close } = await open({ ongesture });
    stage.fit();
    expect(ongesture).not.toHaveBeenCalled();
    emit(viewer, 'canvas-drag');
    emit(viewer, 'canvas-scroll');
    expect(ongesture).toHaveBeenCalledTimes(2);
    close();
  });
});

describe('the overlay slot', () => {
  it('is the photo rectangle on screen, so a layer in photo coordinates follows the zoom', async () => {
    const seen: Array<{ left: number; width: number }> = [];
    const { viewer, close } = await open({
      overlay: createRawSnippet((o: () => { rect: { left: number; width: number } }) => {
        seen.push(o().rect);
        return { render: () => '<i data-testid="layer"></i>' };
      }),
    });
    emit(viewer, 'animation');
    flushSync();
    expect(document.querySelector('[data-testid=stage-overlay]')).not.toBeNull();
    const fitted = document.querySelector<HTMLElement>('[data-testid=stage-overlay]')!;
    expect(fitted.style.width).toBe('1000px');
    viewer.zoom = 2;
    emit(viewer, 'animation');
    flushSync();
    expect(fitted.style.width).toBe('2000px');
    expect(seen.length).toBeGreaterThan(0);
    close();
  });
});
