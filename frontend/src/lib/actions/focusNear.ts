/**
 * Puts keyboard focus back after the item that held it was removed from a list (a dialog's act
 * took its opener out of the page, so there is nothing to return to): the item now at the
 * removed one's position, else the last one, else the list itself (it needs `tabindex="-1"`).
 */
export function focusNear(list: HTMLElement, itemSelector: string, index: number): void {
  const items = list.querySelectorAll<HTMLElement>(itemSelector);
  const target = items[Math.min(index, items.length - 1)] ?? list;
  target.focus();
}
