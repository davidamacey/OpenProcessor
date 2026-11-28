import { describe, expect, it } from 'vitest';
import { formatInstant } from '$lib/format/date';
import {
  labelOpHeading,
  labelOpStillLabel,
  labelOpSubtitle,
  labelOpTitle,
} from './labelOpText';
import type { LabelOp } from '$lib/types_labelOps';

const op = (over: Partial<LabelOp>): LabelOp => ({
  op_id: 'op-1',
  kind: 'label',
  at: '2026-11-12T23:06:00+00:00',
  finished_at: null,
  class_name: 'bottle',
  target_cluster_uid: 'cl-3',
  label_source: 'human',
  reason: null,
  target: 'selection',
  selected: 24,
  count: 24,
  current: 24,
  status: 'written',
  undone: false,
  undoable: true,
  last_undo: null,
  ...over,
});

describe('labelOpTitle', () => {
  it('says what was done to how many items', () => {
    expect(labelOpTitle(op({}))).toBe('Labelled 24 items as bottle');
    expect(labelOpTitle(op({ kind: 'move', count: 3 }))).toBe('Moved 3 items to bottle');
  });
  it('uses the singular for one item, never "1 items"', () => {
    expect(labelOpTitle(op({ count: 1 }))).toBe('Labelled 1 item as bottle');
  });
  it('falls back to the selected count while the count is unknown', () => {
    expect(labelOpTitle(op({ count: null, selected: 5 }))).toBe(
      'Labelled 5 items as bottle',
    );
  });
  it('names the assist loop and the detector adoption', () => {
    expect(labelOpTitle(op({ kind: 'adopt_detector', class_name: null }))).toBe(
      "Adopted the detector's classes for 24 items",
    );
  });

  it('names a bulk accept of confident machine labels', () => {
    expect(labelOpTitle(op({ kind: 'accept_machine', class_name: null }))).toBe(
      'Accepted the confident machine labels of 24 items',
    );
  });
});

const act = (kind: LabelOp['kind'], over: Partial<LabelOp> = {}): LabelOp =>
  op({ ...over, kind });

describe('the acts of leaving items out and putting them back', () => {
  it('uses the words of the Ignore and Restore acts', () => {
    expect(labelOpTitle(act('exclude', { class_name: null, count: 2 }))).toBe(
      'Ignored 2 items',
    );
    expect(labelOpTitle(act('unexclude', { class_name: null, count: 1 }))).toBe(
      'Restored 1 item',
    );
    expect(labelOpHeading(act('exclude'))).toBe('Ignore');
    expect(labelOpHeading(act('unexclude'))).toBe('Restore');
    expect(labelOpHeading(act('move'))).toBe('Move');
  });
  it('counts items still in effect, not still labeled', () => {
    expect(labelOpStillLabel(act('exclude'))).toBe('still in effect');
    expect(labelOpStillLabel(op({}))).toBe('still labeled');
  });
  it('names the served reason unless it is the plain Ignore', () => {
    const left = act('exclude', { reason: 'left_out_of_training', label_source: null });
    expect(labelOpSubtitle(left)).toContain('reason: Left out of training');
    expect(labelOpSubtitle(act('exclude', { reason: 'ignore' }))).not.toContain('reason');
  });
});

describe('labelOpSubtitle', () => {
  it('names the cluster, who did it and when', () => {
    expect(labelOpSubtitle(op({}))).toBe(
      `from cluster cl-3 · by a person · ${formatInstant('2026-11-12T23:06:00+00:00')}`,
    );
  });
  it('leaves out what was not served', () => {
    expect(labelOpSubtitle(op({ target_cluster_uid: null, label_source: 'vlm' }))).toBe(
      `by VLM · ${formatInstant('2026-11-12T23:06:00+00:00')}`,
    );
  });
});
