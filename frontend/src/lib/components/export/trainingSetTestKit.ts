/** Shared fixtures of the training-set component tests: items, served pages, reasons. */
import { mapRawCrop } from '$lib/api_cropMap';
import { makeItem } from '$lib/test/makeItem';
import type { Crop } from '$lib/types';
import type { CursorPage } from '$lib/types_cursor';
import type { ExcludeReasonEntry } from '$lib/types_itemFilter';

export const SENTENCE = 'It leaves the training set. You can put it back.';

export const REASONS: ExcludeReasonEntry[] = [
  { id: 'ignore', label: 'Ignore', confirm: null },
  { id: 'left_out_of_training', label: 'Left out of training', confirm: SENTENCE },
];

export const crops = (...ids: string[]): Crop[] =>
  ids.map((id) => mapRawCrop(makeItem({ crop_id: id })));

export const page = (items: Crop[]): CursorPage<Crop> => ({
  items,
  total: items.length,
  limit: 200,
  next_cursor: null,
  hidden: null,
});

export const tick = () => new Promise((r) => setTimeout(r, 0));

/** jsdom has no observers; the grid and the infinite scroll sentinel only need these stubs. */
export class ObserverStub {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
}
