/**
 * A long press with a finger: `onlongpress` fires once the finger has rested on the node for
 * `ms` without moving more than `slop` pixels. The click that follows the lift is swallowed, so
 * the press does not also open the photo. Touch only: a mouse has its own checks, and the
 * browser's context menu on a long press is suppressed for the node.
 */
export interface LongPressParams {
  onlongpress: (e: PointerEvent) => void;
  ms?: number;
  slop?: number;
}

export function longPress(node: HTMLElement, params: LongPressParams) {
  let current = params;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let originX = 0;
  let originY = 0;
  let fired = false;

  const cancel = (): void => {
    clearTimeout(timer);
    timer = undefined;
  };
  const down = (e: PointerEvent): void => {
    if (e.pointerType !== 'touch') return;
    fired = false;
    originX = e.clientX;
    originY = e.clientY;
    cancel();
    timer = setTimeout(() => {
      timer = undefined;
      fired = true;
      current.onlongpress(e);
    }, current.ms ?? 450);
  };
  const move = (e: PointerEvent): void => {
    if (timer === undefined) return;
    const slop = current.slop ?? 10;
    if (Math.hypot(e.clientX - originX, e.clientY - originY) > slop) cancel();
  };
  const click = (e: MouseEvent): void => {
    if (!fired) return;
    fired = false;
    e.preventDefault();
    e.stopImmediatePropagation();
  };
  const menu = (e: Event): void => {
    if (fired || timer !== undefined) e.preventDefault();
  };

  node.addEventListener('pointerdown', down);
  node.addEventListener('pointermove', move);
  node.addEventListener('pointerup', cancel);
  node.addEventListener('pointercancel', cancel);
  node.addEventListener('click', click, true);
  node.addEventListener('contextmenu', menu);
  return {
    update(next: LongPressParams) {
      current = next;
    },
    destroy() {
      cancel();
      node.removeEventListener('pointerdown', down);
      node.removeEventListener('pointermove', move);
      node.removeEventListener('pointerup', cancel);
      node.removeEventListener('pointercancel', cancel);
      node.removeEventListener('click', click, true);
      node.removeEventListener('contextmenu', menu);
    },
  };
}
