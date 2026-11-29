import { flushSync, mount, unmount } from 'svelte';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import PanoramaView from '$lib/components/library/viewer/PanoramaView.svelte';
import { mountUi } from '$lib/test/mountUi';

// WebGL does not exist in the test browser: the library is a recorder.
const made = vi.hoisted(() => ({
  viewers: [] as Array<{
    options: Record<string, unknown>;
    handlers: Record<string, () => void>;
    destroy: ReturnType<typeof vi.fn>;
  }>,
}));

vi.mock('@photo-sphere-viewer/core', () => ({
  Viewer: class {
    handlers: Record<string, () => void> = {};
    destroy = vi.fn();
    constructor(public options: Record<string, unknown>) {
      made.viewers.push(this);
    }
    addEventListener(type: string, handler: () => void) {
      this.handlers[type] = handler;
    }
  },
}));
vi.mock('@photo-sphere-viewer/core/index.css', () => ({}));

describe('PanoramaView', () => {
  beforeEach(() => {
    made.viewers.length = 0;
  });

  it('opens the picture as a sphere in its own box', () => {
    const host = mountUi(PanoramaView, { url: '/p/preview', onerror: vi.fn() });
    expect(made.viewers).toHaveLength(1);
    const box = host.querySelector('[data-testid=viewer-panorama]');
    expect(made.viewers[0]!.options.panorama).toBe('/p/preview');
    expect(made.viewers[0]!.options.container).toBe(box);
    expect(box!.getAttribute('aria-label')).toMatch(/360/);
  });

  it('is destroyed with the component, so a new photo never leaves a viewer behind', () => {
    const target = document.createElement('div');
    document.body.appendChild(target);
    const instance = mount(PanoramaView, {
      target,
      props: { url: '/p/preview', onerror: vi.fn() },
    });
    flushSync();
    expect(made.viewers[0]!.destroy).not.toHaveBeenCalled();
    unmount(instance);
    expect(made.viewers[0]!.destroy).toHaveBeenCalledTimes(1);
    target.remove();
  });

  it('tells its owner once when the picture cannot be loaded as a sphere', () => {
    const onerror = vi.fn();
    mountUi(PanoramaView, { url: '/p/preview', onerror });
    made.viewers[0]!.handlers['panorama-error']!();
    flushSync();
    expect(onerror).toHaveBeenCalledTimes(1);
  });
});
