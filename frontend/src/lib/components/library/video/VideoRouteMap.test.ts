/**
 * The route map of a video: the marker is a slider for keyboard and screen readers (WAI-ARIA
 * APG slider pattern), a drag moves the video's playhead, the playhead is ignored while the
 * marker is dragged, and the follow switch gives way to the person's own pan. MapLibre needs
 * WebGL2, which jsdom has not, so the map and the marker are small stand-ins that keep the same
 * event contract (`dragstart`/`drag`/`dragend` on a marker; `movestart` with `originalEvent` for
 * a move the person made).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { SvelteMap } from 'svelte/reactivity';
import { mountUi } from '$lib/test/mountUi';
import { mapMeta } from '$lib/test/fixtures/mapMeta';
import type { VideoTrack, VideoTrackPoint } from '$contracts/ts/libraryWire';

type Handler = (event: Record<string, unknown>) => void;

class Emitter {
  handlers = new Map<string, Handler[]>();
  on(type: string, fn: Handler): this {
    this.handlers.set(type, [...(this.handlers.get(type) ?? []), fn]);
    return this;
  }
  once(type: string, fn: Handler): this {
    return this.on(type, fn);
  }
  off(): this {
    return this;
  }
  fire(type: string, event: Record<string, unknown> = {}): void {
    for (const fn of this.handlers.get(type) ?? []) fn({ type, ...event });
  }
}

interface FakeMarker extends Emitter {
  element: HTMLElement;
  lngLat: { lng: number; lat: number };
  setLngLat(ll: { lng: number; lat: number }): FakeMarker;
  getLngLat(): { lng: number; lat: number };
}

const world = vi.hoisted(() => ({
  markers: [] as unknown[],
  maps: [] as unknown[],
  container: null as HTMLElement | null,
  sources: new Map<string, unknown[]>(),
  noWebgl: false,
}));

vi.mock('maplibre-gl', async () => {
  class Marker {
    handlers = new Map<string, Handler[]>();
    element: HTMLElement;
    lngLat = { lng: 0, lat: 0 };
    constructor(options: { element: HTMLElement; draggable?: boolean }) {
      this.element = options.element;
      world.markers.push(this);
    }
    on(type: string, fn: Handler) {
      this.handlers.set(type, [...(this.handlers.get(type) ?? []), fn]);
      return this;
    }
    fire(type: string) {
      for (const fn of this.handlers.get(type) ?? []) fn({ type });
    }
    setLngLat(ll: [number, number] | { lng: number; lat: number }) {
      this.lngLat = Array.isArray(ll) ? { lng: ll[0], lat: ll[1] } : ll;
      return this;
    }
    getLngLat() {
      return this.lngLat;
    }
    getElement() {
      return this.element;
    }
    addTo() {
      document.body.append(this.element);
      return this;
    }
    remove() {
      this.element.remove();
      return this;
    }
  }
  return { Marker };
});

vi.mock('$components/library/places/mapSetup', () => ({
  tokenColour: () => 'rgb(10,132,255)',
  createMap: (
    container: HTMLElement,
    _meta: unknown,
    _bounds: unknown,
    onNoWebgl: () => void,
  ) => {
    world.container = container;
    if (world.noWebgl) {
      onNoWebgl();
      return null;
    }
    const map = new (class extends Emitter {
      easeTo = vi.fn();
      jumpTo = vi.fn();
      addSource = vi.fn((id: string) => world.sources.set(id, []));
      addLayer = vi.fn();
      getSource = (id: string) => ({
        setData: (data: unknown) => world.sources.get(id)?.push(data),
      });
      getContainer = () => container;
      project = (ll: { lng: number; lat: number } | [number, number]) => {
        const [lng, lat] = Array.isArray(ll) ? ll : [ll.lng, ll.lat];
        return { x: lng * 1000, y: -lat * 1000 };
      };
      remove = vi.fn();
    })();
    // The style is "loaded" at once.
    const on = map.on.bind(map);
    map.on = (type, fn) => {
      on(type, fn);
      if (type === 'load') fn({ type });
      return map;
    };
    world.maps.push(map);
    return map;
  },
}));

import VideoRouteMap, { splitRoute } from './VideoRouteMap.svelte';

const point = (i: number, over: Partial<VideoTrackPoint> = {}): VideoTrackPoint => ({
  t_s: i * 10,
  lat: 38.7,
  lon: -9.14 + i * 0.001,
  alt_m: 20,
  speed_mps: 10 / 3.6,
  heading_deg: null,
  ...over,
});

/** Eleven served points, one every 10 s from 0 to 100 s, on one segment. */
function track(over: Partial<VideoTrack> = {}): VideoTrack {
  return {
    image_id: 'v1',
    track_id: 't1',
    source_kind: 'video',
    state: 'ok',
    alignment: 'sample_time',
    note: '',
    empty_title: '',
    no_map_title: 'No map for this library',
    no_map_note: 'The video still plays.',
    source_label: 'GPS from the video',
    source_caption: "From the video's own GPS",
    gap_note: 'No position was recorded at this moment.',
    interpolate: true,
    covered_from_s: 0,
    covered_to_s: 100,
    bbox: [-9.14, 38.7, -9.13, 38.7],
    segments: [{ points: Array.from({ length: 11 }, (_, i) => point(i)) }],
    thinned: false,
    ...over,
  };
}

const live = new SvelteMap<string, unknown>();

interface Spies {
  onseek: ReturnType<typeof vi.fn>;
  onscrubstart: ReturnType<typeof vi.fn>;
  onscrubend: ReturnType<typeof vi.fn>;
  onmoment: ReturnType<typeof vi.fn>;
}

function mountMap(over: Record<string, unknown> = {}): { root: HTMLElement } & Spies {
  const spies: Spies = {
    onseek: vi.fn(),
    onscrubstart: vi.fn(),
    onscrubend: vi.fn(),
    onmoment: vi.fn(),
  };
  live.clear();
  live.set('t', 0);
  const root = mountUi(VideoRouteMap, {
    meta: mapMeta(),
    track: track(),
    get t() {
      return live.get('t') as number;
    },
    duration: 100,
    readyS: null,
    ...spies,
    ...over,
  });
  return { root, ...spies };
}

const marker = (): FakeMarker => world.markers.at(-1) as FakeMarker;
const el = (): HTMLElement => marker().element;
const map = () =>
  world.maps.at(-1) as Emitter & {
    easeTo: ReturnType<typeof vi.fn>;
    jumpTo: ReturnType<typeof vi.fn>;
  };

function press(key: string, init: KeyboardEventInit = {}): KeyboardEvent {
  const event = new KeyboardEvent('keydown', {
    key,
    bubbles: true,
    cancelable: true,
    ...init,
  });
  el().dispatchEvent(event);
  flushSync();
  return event;
}

/** Puts the dragged marker where the pointer is, then reports a drag step. */
function dragTo(lon: number): void {
  marker().setLngLat({ lng: lon, lat: 38.7 });
  marker().fire('drag');
  flushSync();
}

beforeEach(() => {
  world.markers.length = 0;
  world.maps.length = 0;
  world.sources.clear();
  world.noWebgl = false;
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
  document.body.innerHTML = '';
});

describe('the marker as a slider', () => {
  it('names itself, its range and its value for assistive technology', () => {
    live.set('t', 0);
    mountMap({
      get t() {
        return 83;
      },
      duration: 245,
    });
    expect(el().getAttribute('role')).toBe('slider');
    expect(el().getAttribute('tabindex')).toBe('0');
    expect(el().getAttribute('aria-label')).toBe('Position on the route');
    expect(el().getAttribute('aria-valuemin')).toBe('0');
    expect(el().getAttribute('aria-valuemax')).toBe('245');
    expect(el().getAttribute('aria-valuenow')).toBe('83');
    expect(el().getAttribute('aria-valuetext')).toBe('1:23 of 4:05, 10 km/h');
    expect(el().dataset.t).toBe('83');
  });

  it('is at least 24 by 24 px (WCAG 2.2, 2.5.8)', () => {
    mountMap();
    expect(el().className).toMatch(/\bsize-8\b/);
  });

  it('steps to the next and previous served point with the arrow keys', () => {
    const { onseek } = mountMap({
      get t() {
        return 15;
      },
    });
    press('ArrowRight');
    expect(onseek).toHaveBeenLastCalledWith(20);
    press('ArrowLeft');
    expect(onseek).toHaveBeenLastCalledWith(10);
    expect(el().getAttribute('aria-valuenow')).toBe('10');
  });

  it('steps ten points with Shift and goes to the ends with Home and End', () => {
    const { onseek } = mountMap({
      get t() {
        return 0;
      },
    });
    press('ArrowRight', { shiftKey: true });
    expect(onseek).toHaveBeenLastCalledWith(100);
    press('Home');
    expect(onseek).toHaveBeenLastCalledWith(0);
    press('End');
    expect(onseek).toHaveBeenLastCalledWith(100);
    press('ArrowLeft', { shiftKey: true });
    expect(onseek).toHaveBeenLastCalledWith(0);
  });

  it('keeps the arrow keys from panning the map', () => {
    mountMap();
    const reached = vi.fn();
    document.body.addEventListener('keydown', reached);
    const event = press('ArrowRight');
    expect(event.defaultPrevented).toBe(true);
    expect(reached).not.toHaveBeenCalled();
    document.body.removeEventListener('keydown', reached);
  });

  it('does not seek past the part a transcode has ready', () => {
    const { onseek } = mountMap({
      get t() {
        return 0;
      },
      readyS: 35,
    });
    press('End');
    expect(onseek).toHaveBeenLastCalledWith(35);
  });
});

describe('dragging the marker', () => {
  it('reports the start and the final moment, and seeks to the nearest point on the line', () => {
    const { onscrubstart, onscrubend } = mountMap();
    marker().fire('dragstart');
    expect(onscrubstart).toHaveBeenCalledTimes(1);
    // Point 3 is at lon -9.137 (x = -9137): the pointer is a little beyond it.
    dragTo(-9.1365);
    marker().fire('dragend');
    expect(onscrubend).toHaveBeenCalledTimes(1);
    expect(onscrubend.mock.calls[0]![0]).toBeCloseTo(35, 5);
  });

  it('ignores the playhead until the drag ends, and does not jump back', () => {
    mountMap();
    marker().fire('dragstart');
    dragTo(-9.1365);
    live.set('t', 80);
    flushSync();
    expect(el().getAttribute('aria-valuenow')).toBe('35');
    marker().fire('dragend');
    live.set('t', 36);
    flushSync();
    expect(el().getAttribute('aria-valuenow')).toBe('36');
  });

  it('seeks at most every 150 ms while dragging', () => {
    const { onseek } = mountMap();
    marker().fire('dragstart');
    dragTo(-9.139);
    expect(onseek).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(100);
    dragTo(-9.138);
    expect(onseek).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(60);
    dragTo(-9.137);
    expect(onseek).toHaveBeenCalledTimes(2);
  });

  it('snaps the marker back onto the served line', () => {
    mountMap();
    marker().fire('dragstart');
    marker().setLngLat({ lng: -9.1365, lat: 38.9 });
    marker().fire('drag');
    expect(marker().getLngLat().lat).toBeCloseTo(38.7, 6);
  });
});

describe('clicking the map', () => {
  const click = (x: number, y: number, target: EventTarget | null = null) => {
    map().fire('click', { point: { x, y }, originalEvent: { target } });
    flushSync();
  };

  it('takes the dot to the nearest spot of the route and asks for that moment', () => {
    const { onseek } = mountMap();
    // Point 3 is at x = -9137, y = -38700; the click is 10 px below it.
    click(-9137, -38690);
    expect(onseek).toHaveBeenLastCalledWith(30);
    expect(el().getAttribute('aria-valuenow')).toBe('30');
  });

  it('goes to the nearest end of the route for a click far from it', () => {
    const { onseek } = mountMap();
    click(-9200, -38700);
    expect(onseek).toHaveBeenLastCalledWith(0);
  });

  it('leaves a click on the marker itself to the marker', () => {
    const { onseek } = mountMap();
    click(-9137, -38700, el());
    expect(onseek).not.toHaveBeenCalled();
  });
});

describe('a moment outside the route', () => {
  it('greys the marker and says the served gap sentence once', () => {
    const { root } = mountMap({
      track: track({
        segments: [{ points: [point(0), point(1)] }, { points: [point(8), point(9)] }],
      }),
      get t() {
        return 45;
      },
    });
    expect(el().dataset.fix).toBe('none');
    const status = root.querySelector('[data-testid="route-gap-note"]')!;
    expect(status.getAttribute('role')).toBe('status');
    expect(status.textContent).toBe('No position was recorded at this moment.');
  });

  it('says nothing while the moment is on the route', () => {
    const { root } = mountMap();
    expect(el().dataset.fix).toBe('on');
    expect(root.querySelector('[data-testid="route-gap-note"]')!.textContent).toBe('');
  });
});

describe('follow', () => {
  function follow(root: HTMLElement): HTMLButtonElement {
    return root.querySelector('[data-testid="route-follow"]') as HTMLButtonElement;
  }

  function sizeTheMap(): void {
    Object.defineProperty(world.container, 'clientWidth', { value: 1000 });
    Object.defineProperty(world.container, 'clientHeight', { value: 600 });
  }

  it('is a pressed-state switch named for what it does, off at first', () => {
    const { root } = mountMap();
    expect(follow(root).textContent).toContain('Follow the video');
    expect(follow(root).getAttribute('aria-pressed')).toBe('false');
    follow(root).click();
    flushSync();
    expect(follow(root).getAttribute('aria-pressed')).toBe('true');
  });

  it('eases to the marker once it leaves the middle 60 percent, at most twice a second', () => {
    const { root } = mountMap();
    sizeTheMap();
    follow(root).click();
    flushSync();
    // x = -9140 + i; the fake projection puts every point near x = -9140, far outside 0..1000.
    live.set('t', 10);
    flushSync();
    expect(map().easeTo).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(200);
    live.set('t', 20);
    flushSync();
    expect(map().easeTo).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(400);
    live.set('t', 30);
    flushSync();
    expect(map().easeTo).toHaveBeenCalledTimes(2);
  });

  it('applies the last step that came too soon once the wait is over', () => {
    const { root } = mountMap();
    sizeTheMap();
    follow(root).click();
    flushSync();
    live.set('t', 10);
    flushSync();
    expect(map().easeTo).toHaveBeenCalledTimes(1);
    live.set('t', 20);
    flushSync();
    expect(map().easeTo).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(500);
    expect(map().easeTo).toHaveBeenCalledTimes(2);
  });

  it('does not move the map while following a marker in the middle of the view', () => {
    const { root } = mountMap();
    sizeTheMap();
    map().on('x', () => {});
    marker().setLngLat({ lng: 0.5, lat: -0.3 });
    follow(root).click();
    flushSync();
    expect(map().easeTo).not.toHaveBeenCalled();
  });

  it('jumps instead of easing when the person prefers reduced motion', () => {
    vi.stubGlobal('matchMedia', (query: string) => ({
      matches: query.includes('reduce'),
      media: query,
    }));
    const { root } = mountMap();
    sizeTheMap();
    follow(root).click();
    flushSync();
    live.set('t', 10);
    flushSync();
    expect(map().jumpTo).toHaveBeenCalledTimes(1);
    expect(map().easeTo).not.toHaveBeenCalled();
    vi.unstubAllGlobals();
  });

  it('turns off when the person pans or zooms, not when the map moves by itself', () => {
    const { root } = mountMap();
    follow(root).click();
    flushSync();
    map().fire('movestart', {});
    flushSync();
    expect(follow(root).getAttribute('aria-pressed')).toBe('true');
    map().fire('movestart', { originalEvent: new MouseEvent('mousedown') });
    flushSync();
    expect(follow(root).getAttribute('aria-pressed')).toBe('false');
  });
});

describe('the drawn route', () => {
  it('draws the part beyond the prepared seconds apart, meeting the ready part', () => {
    const { ready, pending } = splitRoute(track().segments, 35);
    expect(ready[0]).toHaveLength(4);
    expect(pending[0]).toHaveLength(8);
    expect(pending[0]![0]).toEqual(ready[0]!.at(-1));
  });

  it('draws everything as ready when nothing is being prepared', () => {
    const { ready, pending } = splitRoute(track().segments, null);
    expect(ready[0]).toHaveLength(11);
    expect(pending).toEqual([]);
  });

  it('puts the cut on the map sources', () => {
    mountMap({ readyS: 35 });
    const pending = world.sources.get('video-pending')!.at(-1) as {
      geometry: { coordinates: unknown[][] };
    };
    expect(pending.geometry.coordinates[0]).toHaveLength(8);
  });
});

describe('a browser without WebGL2', () => {
  it('says so in place and hides the map and its follow switch', () => {
    world.noWebgl = true;
    const { root } = mountMap();
    expect(
      root.querySelector('[data-testid="map-webgl-unsupported"]')?.textContent,
    ).toContain('WebGL2');
    expect(
      root.querySelector('[data-testid="video-route-map"]')?.classList.contains('hidden'),
    ).toBe(true);
  });
});
