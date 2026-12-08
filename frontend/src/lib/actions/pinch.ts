/**
 * A pinch with two fingers, or on a trackpad: `onpinch('in')` when the fingers spread apart,
 * `onpinch('out')` when they come together, once per gesture. A trackpad pinch reaches the page
 * as a wheel event with Ctrl held; it is taken here (and the browser's own page zoom kept off
 * it) once enough of it has gathered. Pointer events follow the MDN guide "Pinch zoom
 * gestures"; the node needs `touch-action: pan-y` so the browser leaves two-finger gestures to
 * the page.
 */
export interface PinchParams {
  onpinch: (direction: 'in' | 'out') => void;
}

/** How far the fingers must travel, as a share of their first distance, to count. */
const SPREAD = 1.5;
const GATHER = 1 / SPREAD;
/** Wheel distance a trackpad pinch gathers before it counts, and the pause that starts it over. */
const WHEEL_STEP = 100;
const WHEEL_PAUSE_MS = 300;

export function pinch(node: HTMLElement, params: PinchParams) {
  let current = params;
  const fingers = new Map<number, { x: number; y: number }>();
  let start = 0;
  let done = false;
  let wheelSum = 0;
  let wheelAt = 0;

  const gap = (): number => {
    const [a, b] = [...fingers.values()] as [
      { x: number; y: number },
      { x: number; y: number },
    ];
    return Math.hypot(a.x - b.x, a.y - b.y);
  };
  const down = (e: PointerEvent): void => {
    if (e.pointerType !== 'touch') return;
    fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (fingers.size === 2) {
      start = gap();
      done = false;
    }
  };
  const move = (e: PointerEvent): void => {
    if (!fingers.has(e.pointerId)) return;
    fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (fingers.size !== 2 || done || start === 0) return;
    const ratio = gap() / start;
    if (ratio >= SPREAD) current.onpinch('in');
    else if (ratio <= GATHER) current.onpinch('out');
    else return;
    done = true;
  };
  const up = (e: PointerEvent): void => {
    fingers.delete(e.pointerId);
  };
  const wheel = (e: WheelEvent): void => {
    if (!e.ctrlKey) return;
    e.preventDefault();
    if (e.timeStamp - wheelAt > WHEEL_PAUSE_MS) wheelSum = 0;
    wheelAt = e.timeStamp;
    wheelSum += e.deltaY;
    if (Math.abs(wheelSum) < WHEEL_STEP) return;
    current.onpinch(wheelSum < 0 ? 'in' : 'out');
    wheelSum = 0;
  };

  node.addEventListener('pointerdown', down);
  node.addEventListener('pointermove', move);
  node.addEventListener('pointerup', up);
  node.addEventListener('pointercancel', up);
  node.addEventListener('wheel', wheel, { passive: false });
  return {
    update(next: PinchParams) {
      current = next;
    },
    destroy() {
      node.removeEventListener('pointerdown', down);
      node.removeEventListener('pointermove', move);
      node.removeEventListener('pointerup', up);
      node.removeEventListener('pointercancel', up);
      node.removeEventListener('wheel', wheel);
    },
  };
}
