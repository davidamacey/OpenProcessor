import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { pinch } from './pinch';

const touch = (
  node: HTMLElement,
  type: string,
  pointerId: number,
  x: number,
  y = 0,
): void => {
  node.dispatchEvent(
    new PointerEvent(type, {
      bubbles: true,
      pointerType: 'touch',
      pointerId,
      clientX: x,
      clientY: y,
    }),
  );
};

describe('pinch', () => {
  let node: HTMLDivElement;
  const onpinch = vi.fn();
  beforeEach(() => {
    onpinch.mockReset();
    node = document.createElement('div');
    document.body.append(node);
  });
  afterEach(() => node.remove());

  it('says "in" when two fingers spread apart, once for the gesture', () => {
    const action = pinch(node, { onpinch });
    touch(node, 'pointerdown', 1, 100);
    touch(node, 'pointerdown', 2, 200);
    touch(node, 'pointermove', 2, 230);
    expect(onpinch).not.toHaveBeenCalled();
    touch(node, 'pointermove', 2, 300);
    expect(onpinch).toHaveBeenCalledExactlyOnceWith('in');
    touch(node, 'pointermove', 2, 400);
    expect(onpinch).toHaveBeenCalledOnce();
    action.destroy();
  });

  it('says "out" when two fingers come together', () => {
    const action = pinch(node, { onpinch });
    touch(node, 'pointerdown', 1, 100);
    touch(node, 'pointerdown', 2, 300);
    touch(node, 'pointermove', 2, 150);
    expect(onpinch).toHaveBeenCalledExactlyOnceWith('out');
    action.destroy();
  });

  it('can pinch again after the fingers lift', () => {
    const action = pinch(node, { onpinch });
    for (const dir of [300, 150]) {
      touch(node, 'pointerdown', 1, 100);
      touch(node, 'pointerdown', 2, 200);
      touch(node, 'pointermove', 2, dir);
      touch(node, 'pointerup', 2, dir);
      touch(node, 'pointerup', 1, 100);
    }
    expect(onpinch.mock.calls).toEqual([['in'], ['out']]);
    action.destroy();
  });

  it('ignores one finger and the mouse', () => {
    const action = pinch(node, { onpinch });
    touch(node, 'pointerdown', 1, 100);
    touch(node, 'pointermove', 1, 400);
    node.dispatchEvent(
      new PointerEvent('pointerdown', { pointerType: 'mouse', pointerId: 5, clientX: 1 }),
    );
    node.dispatchEvent(
      new PointerEvent('pointerdown', {
        pointerType: 'mouse',
        pointerId: 6,
        clientX: 500,
      }),
    );
    expect(onpinch).not.toHaveBeenCalled();
    action.destroy();
  });

  it('takes a trackpad pinch (a wheel with Ctrl) and keeps the browser from zooming the page', () => {
    const action = pinch(node, { onpinch });
    const wheel = (deltaY: number, ctrlKey: boolean) => {
      const e = new WheelEvent('wheel', {
        deltaY,
        ctrlKey,
        bubbles: true,
        cancelable: true,
      });
      node.dispatchEvent(e);
      return e;
    };
    expect(wheel(-120, false).defaultPrevented).toBe(false);
    expect(onpinch).not.toHaveBeenCalled();
    expect(wheel(-20, true).defaultPrevented).toBe(true);
    expect(onpinch).not.toHaveBeenCalled();
    wheel(-80, true);
    expect(onpinch).toHaveBeenCalledExactlyOnceWith('in');
    wheel(200, true);
    expect(onpinch).toHaveBeenLastCalledWith('out');
    action.destroy();
  });
});
