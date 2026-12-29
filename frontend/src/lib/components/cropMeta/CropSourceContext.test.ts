import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import type { Crop } from '$lib/types';
import CropSourceContext from './CropSourceContext.svelte';

const crop = (id: string): Crop => ({ id, class_name: `cls-${id}` }) as unknown as Crop;

let instance: Record<string, unknown> | undefined;
let target: HTMLDivElement;

afterEach(() => {
  if (instance) unmount(instance);
  instance = undefined;
  target?.remove();
});

describe('CropSourceContext siblings', () => {
  it('a sibling click opens that crop', () => {
    const onopencrop = vi.fn();
    const sibling = crop('s1');
    const loader = {
      imageMeta: { width: 10, height: 10, source: 'x', indexed_at: null },
      siblings: [sibling, crop('s2')],
      imageError: null,
      imageLoading: false,
      contextRes: null,
    };
    target = document.createElement('div');
    document.body.appendChild(target);
    instance = mount(CropSourceContext, {
      target,
      props: { crop: crop('c0'), loader, onopencrop } as never,
    });
    flushSync();
    const buttons = target.querySelectorAll('button[data-testid="sibling-crop"]');
    expect(buttons).toHaveLength(2);
    (buttons[0] as HTMLElement).click();
    expect(onopencrop).toHaveBeenCalledWith(sibling);
  });
});

describe('CropSourceContext outlines', () => {
  const contextRes = {
    image: {
      image_id: 'img-1',
      file_url: '/images/img-1/file',
      width: 100,
      height: 50,
    },
    boxes: [],
    detectors: [],
  };

  function draw(over: Partial<Crop>): SVGPolygonElement[] {
    const loader = {
      imageMeta: { width: 100, height: 50, source: 'x', indexed_at: null },
      siblings: [],
      imageError: null,
      imageLoading: false,
      contextRes,
    };
    target = document.createElement('div');
    document.body.appendChild(target);
    instance = mount(CropSourceContext, {
      target,
      props: { crop: { ...crop('c0'), ...over }, loader } as never,
    });
    flushSync();
    return [
      ...target.querySelectorAll<SVGPolygonElement>(
        '[data-testid="overlay-extra-polygon"]',
      ),
    ];
  }

  it('draws one polygon from the four corners of a rotated box, as served', () => {
    const polygons = draw({
      obb_corners: [
        [0.5, 0.75],
        [1.02, 0.5],
        [0.5, 0.25],
        [0.25, 0.5],
      ],
    });
    expect(polygons).toHaveLength(1);
    expect(polygons[0]!.getAttribute('points')).toBe(
      '0.5,0.75 1.02,0.5 0.5,0.25 0.25,0.5',
    );
    expect(polygons[0]!.textContent?.trim()).toBe('rotated box');
  });

  it('draws none for an item with no rotated box', () => {
    expect(draw({ obb_corners: null })).toHaveLength(0);
  });
});
