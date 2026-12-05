import { afterEach, describe, expect, it } from 'vitest';
import { focusNear } from './focusNear';

afterEach(() => {
  document.body.innerHTML = '';
});

function list(n: number): HTMLElement {
  const ul = document.createElement('ul');
  ul.tabIndex = -1;
  for (let i = 0; i < n; i++) {
    const b = document.createElement('button');
    b.className = 'tile';
    b.id = `t${i}`;
    ul.append(b);
  }
  document.body.append(ul);
  return ul;
}

describe('focusNear', () => {
  it('focuses the item now at the removed index', () => {
    list(3);
    focusNear(document.querySelector('ul')!, '.tile', 1);
    expect(document.activeElement?.id).toBe('t1');
  });

  it('falls back to the last item when the removed one was last', () => {
    list(2);
    focusNear(document.querySelector('ul')!, '.tile', 2);
    expect(document.activeElement?.id).toBe('t1');
  });

  it('focuses the container when nothing is left', () => {
    const ul = list(0);
    focusNear(ul, '.tile', 0);
    expect(document.activeElement).toBe(ul);
  });
});
