import { slotOf } from '$lib/annotations/cropSlots';
import type { Crop } from '$lib/types';
import type { SlotKey, SlotSpec } from '$lib/annotations/types';

/** The machine rejection the Review pane words in its reason row. */
export interface PaneRejection {
  slot: SlotKey;
  reason: string;
}

/**
 * The rejection the Review pane shows for `item` in the queue of `slot`; `null` in a queue without a
 * slot and for an item with none (the pane then shows the served `reason`). A slot that holds a list
 * of boxes is read from its first rejected box; the item's own field may hold a reviewer's note instead.
 */
export function paneRejection(item: Crop, slot: SlotSpec | null): PaneRejection | null {
  if (!slot) return null;
  const data = slotOf(item, slot);
  const reason =
    slot.capabilities.subBox?.listField != null
      ? data?.subBoxes?.find((b) => b.state === 'rejected')?.rejectionReason
      : data?.lifecycle?.rejectionReason;
  return reason ? { slot: slot.key, reason } : null;
}
