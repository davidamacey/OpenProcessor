/**
 * The element a list scrolls in: the nearest ancestor whose overflow is auto or scroll, else
 * null (the viewport). Most screens scroll inside a flex child, so an observer or a virtualiser
 * rooted at the viewport would never fire there.
 */
export function findScrollRoot(node: HTMLElement): HTMLElement | null {
  let cur: HTMLElement | null = node.parentElement;
  while (cur && cur !== document.body) {
    const style = getComputedStyle(cur);
    const oy = style.overflowY;
    const ox = style.overflowX;
    if (oy === 'auto' || oy === 'scroll' || ox === 'auto' || ox === 'scroll') {
      return cur;
    }
    cur = cur.parentElement;
  }
  return null;
}
