/**
 * How /review words and styles rejections: the rejection_reasons vocabulary,
 * region_bbox_correct, and the per-item reason (region_rejection_reason wins
 * over the generic reason string). Static source scan (no
 * @testing-library/svelte in this repo; see reviewFilterConsistency.test.ts's
 * header comment for the established precedent).
 */
import { describe, expect, it } from 'vitest';
import type { SlotSpec } from '$lib/annotations/types';
import { paneRejection } from '$lib/review/paneRejection';
import { widgetTagServedSlot } from '$lib/test/fixtures/regionSlot';
import type { Crop } from '$lib/types';
import { reviewSource } from '$lib/testing/reviewPageSources';

const panelSrc = reviewSource('lib/components/review/ReviewSlotPanel.svelte');
const metaSrc = reviewSource('lib/components/review/ReviewItemMeta.svelte');

describe("a box's bbox_correct verdict folded into the Status row", () => {
  it('the inline slot panel renders a "model: box wrong" chip gated on the selected box\'s bboxCorrect === false', () => {
    expect(panelSrc).toMatch(/selectedSlotBox\?\.bboxCorrect === false/);
    expect(panelSrc).toMatch(/model: box wrong/);
  });
});

describe('per-item reason wording — region_rejection_reason wins over the generic reason string', () => {
  it('paneRejection reads the first rejected box of a box list, never the field of the item', () => {
    const multi = widgetTagServedSlot;
    expect(multi.capabilities.subBox?.listField).toBeTruthy();
    const item = {
      slots: {
        [multi.key]: {
          present: true,
          subBoxes: [
            { state: 'accepted', rejectionReason: null },
            { state: 'rejected', rejectionReason: 'too_small' },
          ],
          lifecycle: { rejectionReason: 'a note' },
        },
      },
    } as unknown as Crop;
    expect(paneRejection(item, multi)).toEqual({ slot: multi.key, reason: 'too_small' });
    const single = {
      ...multi,
      capabilities: { ...multi.capabilities, subBox: undefined },
    } as unknown as SlotSpec;
    expect(paneRejection(item, single)?.reason).toBe('a note');
    expect(paneRejection(item, null)).toBeNull();
  });

  it('the Reason row falls back to current.reason ONLY when there is no currentSlotRejectionReason', () => {
    const idx = metaSrc.indexOf('{#if currentSlotRejectionReason}');
    expect(idx).toBeGreaterThan(-1);
    const block = metaSrc.slice(idx, metaSrc.indexOf('{/if}', idx) + 5);
    expect(block).toMatch(/\{:else\}/);
    expect(block).toMatch(/current\.reason \?\? '—'/);
    // The rejection branch must use the vocabulary label, never the raw
    // per-item `reason` string (which always says "verifier rejected
    // this candidate (…)", wrong wording for a needs_human item).
    const rejectionBranch = block.slice(0, block.indexOf('{:else}'));
    expect(rejectionBranch).toMatch(/regionVocabularyStore\.rejectionReasonLabel\(/);
    expect(rejectionBranch).not.toMatch(/current\.reason/);
  });

  it("a needs_human item's Reason-row label is never worded as a rejection", () => {
    const idx = metaSrc.indexOf('{#if currentSlotRejectionReason}');
    const block = metaSrc.slice(idx, metaSrc.indexOf('{:else}', idx));
    expect(block).toMatch(/reasonKind === 'needs_human' \? 'Needs review' : 'Rejection'/);
  });
});

describe('rejected-box badges style by the served rejection kind (never "rejected" for needs_human)', () => {
  it('the W8 multi-box panel badges each rejected box, branching on rejectionReasonKind, not just presence of a reason', () => {
    // no
    // separate "candidate" concept — one badge per rejected SlotBox.
    expect(panelSrc).toMatch(/<RejectedBoxChips\s+boxes=\{multiBox\.boxes\}/);
    const chips = reviewSource('lib/components/review/RejectedBoxChips.svelte');
    expect(chips).toMatch(/boxes\.filter\(\(b\) => b\.state === 'rejected'\)/);
    expect(chips).toMatch(/\{@const kind = regionVocabularyStore\.rejectionReasonKind\(/);
    expect(chips).toMatch(
      /kind === 'needs_human' \? 'candidate · needs review' : 'rejected · confirm to accept'/,
    );
  });
});
