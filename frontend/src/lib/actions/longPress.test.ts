import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { longPress } from './longPress';

function press(node: HTMLElement, type: string, init: PointerEventInit = {}): void {
  node.dispatchEvent(
    new PointerEvent(type, { bubbles: true, pointerType: 'touch', ...init }),
  );
}

describe('longPress', () => {
  let node: HTMLButtonElement;
  const onlongpress = vi.fn();
  beforeEach(() => {
    vi.useFakeTimers();
    onlongpress.mockReset();
    node = document.createElement('button');
    document.body.append(node);
  });
  afterEach(() => {
    vi.useRealTimers();
    node.remove();
  });

  it('fires once after the finger rests, and swallows the click that follows the lift', () => {
    const onclick = vi.fn();
    node.addEventListener('click', onclick);
    const action = longPress(node, { onlongpress });
    press(node, 'pointerdown', { clientX: 5, clientY: 5 });
    vi.advanceTimersByTime(449);
    expect(onlongpress).not.toHaveBeenCalled();
    vi.advanceTimersByTime(2);
    expect(onlongpress).toHaveBeenCalledOnce();
    press(node, 'pointerup');
    node.click();
    expect(onclick).not.toHaveBeenCalled();
    node.click();
    expect(onclick).toHaveBeenCalledOnce();
    action.destroy();
  });

  it('a short tap does nothing and its click goes through', () => {
    const onclick = vi.fn();
    node.addEventListener('click', onclick);
    const action = longPress(node, { onlongpress });
    press(node, 'pointerdown');
    vi.advanceTimersByTime(100);
    press(node, 'pointerup');
    vi.advanceTimersByTime(1000);
    node.click();
    expect(onlongpress).not.toHaveBeenCalled();
    expect(onclick).toHaveBeenCalledOnce();
    action.destroy();
  });

  it('a finger that moves away is a scroll, not a press', () => {
    const action = longPress(node, { onlongpress });
    press(node, 'pointerdown', { clientX: 0, clientY: 0 });
    press(node, 'pointermove', { clientX: 0, clientY: 30 });
    vi.advanceTimersByTime(1000);
    expect(onlongpress).not.toHaveBeenCalled();
    action.destroy();
  });

  it('ignores a mouse', () => {
    const action = longPress(node, { onlongpress });
    press(node, 'pointerdown', { pointerType: 'mouse' });
    vi.advanceTimersByTime(1000);
    expect(onlongpress).not.toHaveBeenCalled();
    action.destroy();
  });
});
