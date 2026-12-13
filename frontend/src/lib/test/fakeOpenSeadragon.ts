/**
 * A stand-in for `openseadragon` in component tests: the library draws on a canvas, which the test
 * window does not have. `viewers` records every viewer a component made (its options, its handlers
 * and the calls made on its viewport), and `emit` fires a viewer event the way the library does.
 */
export interface FakeViewer {
  options: Record<string, unknown>;
  handlers: Map<string, Array<(event: unknown) => void>>;
  calls: Array<[string, ...unknown[]]>;
  destroyed: boolean;
  centre: { x: number; y: number };
  zoom: number;
}

export const viewers: FakeViewer[] = [];

class Point {
  constructor(
    public x: number,
    public y: number,
  ) {}
}

export function emit(viewer: FakeViewer, name: string, event: unknown = {}): void {
  for (const handler of viewer.handlers.get(name) ?? []) handler(event);
}

function OpenSeadragon(options: Record<string, unknown>) {
  const viewer: FakeViewer = {
    options,
    handlers: new Map(),
    calls: [],
    destroyed: false,
    centre: { x: 0.5, y: 0.375 },
    zoom: 1,
  };
  viewers.push(viewer);
  return {
    addHandler(name: string, handler: (event: unknown) => void) {
      viewer.handlers.set(name, [...(viewer.handlers.get(name) ?? []), handler]);
    },
    destroy() {
      viewer.destroyed = true;
    },
    viewport: {
      getCenter: () => viewer.centre,
      getZoom: () => viewer.zoom,
      zoomTo(zoom: number, _ref: unknown, immediately: boolean) {
        viewer.zoom = zoom;
        viewer.calls.push(['zoomTo', zoom, immediately]);
      },
      panTo(point: Point, immediately: boolean) {
        viewer.centre = { x: point.x, y: point.y };
        viewer.calls.push(['panTo', point.x, point.y, immediately]);
      },
    },
  };
}
OpenSeadragon.Point = Point;

export default { default: OpenSeadragon };
