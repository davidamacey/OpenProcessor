/**
 * The keys of a grid of faces, as keymap actions (never a new global listener): `library.toggle_select`
 * chooses the face that holds the focus, `library.extend_*` move the focus to its neighbour and choose
 * the range, `library.move_*` only move the focus, `library.select_all` chooses the faces loaded so
 * far and `library.escape` clears the choice. A neighbour left or right is the next face in the served
 * order; up and down are the nearest tile of the row above or below (`nearestInRow`), among the tiles
 * the virtual list has in the page.
 */
import type { FaceSelection } from '$lib/components/library/people/faceSelection.svelte';
import { nearestInRow, neighbourId, type TileRect } from '$lib/library/gridKeys';
import { keyboardStore } from '$stores/keyboard.svelte';

type Dir = 'left' | 'right' | 'up' | 'down';

const GRID = '[data-testid="faces-grid"]';
const TILE = '[data-face-id]';

function focusedTile(): HTMLElement | null {
  const active = document.activeElement;
  if (!(active instanceof HTMLElement) || !active.closest(GRID)) return null;
  return active.closest<HTMLElement>(TILE);
}

function tileOf(id: string): HTMLElement | null {
  return document.querySelector<HTMLElement>(
    `${GRID} [data-face-id="${CSS.escape(id)}"]`,
  );
}

function neighbour(from: HTMLElement, dir: Dir, shown: readonly string[]): string | null {
  const id = from.dataset.faceId!;
  if (dir === 'left' || dir === 'right')
    return neighbourId(shown, id, dir === 'right' ? 1 : -1);
  const rects: TileRect[] = Array.from(
    document.querySelectorAll<HTMLElement>(`${GRID} ${TILE}`),
    (el) => {
      const r = el.getBoundingClientRect();
      return {
        id: el.dataset.faceId!,
        top: r.top,
        left: r.left,
        width: r.width,
        height: r.height,
      };
    },
  );
  const here = rects.find((r) => r.id === id);
  return here ? nearestInRow(here, rects, dir) : null;
}

/** Moves the focus to the neighbour (`extend`: and chooses the range up to it). False when the
 *  focus is not on a face, so the key is left to the page. */
function step(
  dir: Dir,
  extend: boolean,
  selection: FaceSelection,
  shown: readonly string[],
): boolean {
  const from = focusedTile();
  if (!from) return false;
  const next = neighbour(from, dir, shown);
  if (next === null) return true;
  if (extend) {
    if (selection.empty) selection.toggle(from.dataset.faceId!);
    selection.extendTo(next, shown);
  }
  const el = tileOf(next);
  el?.querySelector<HTMLElement>('button')?.focus({ preventScroll: true });
  el?.scrollIntoView({ block: 'nearest' });
  return true;
}

/** Registers the grid's keys; returns the function that takes them off again. */
export function listenForFaceKeys(
  selection: FaceSelection,
  shown: () => readonly string[],
): () => void {
  keyboardStore.setScope('library');
  const dirs = ['left', 'right', 'up', 'down'] as const;
  const offs = [
    ...dirs.flatMap((dir) => [
      keyboardStore.registerAction(
        `library.move_${dir}`,
        () => step(dir, false, selection, shown()),
        'library',
      ),
      keyboardStore.registerAction(
        `library.extend_${dir}`,
        () => step(dir, true, selection, shown()),
        'library',
      ),
    ]),
    keyboardStore.registerAction(
      'library.toggle_select',
      () => {
        const focused = focusedTile();
        if (!focused) return false;
        selection.toggle(focused.dataset.faceId!);
      },
      'library',
    ),
    keyboardStore.registerAction(
      'library.select_all',
      () => {
        if (shown().length === 0) return false;
        selection.selectLoaded(shown());
      },
      'library',
    ),
    keyboardStore.registerAction(
      'library.escape',
      () => {
        if (selection.empty) return false;
        selection.clear();
      },
      'library',
    ),
  ];
  return () => offs.forEach((off) => off());
}
