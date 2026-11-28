import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import type { AuditRow, ExclusionCoverage } from '$contracts/ts/libraryWire';
import CoveragePanel from './CoveragePanel.svelte';

const run: AuditRow = {
  run_at: '2026-11-27T21:00:00Z',
  n_photos_excluded: 12,
  n_candidates: 3,
  n_reviewed: 1,
  n_pending_faces: 0,
  thresholds: {},
  face_model: 'arcface',
  sweep_state: 'done',
};

const coverage: ExclusionCoverage = {
  n_excluded: 12,
  n_candidates: 3,
  n_reviewed: 1,
  n_waiting_faces: 0,
  waiting_note: null,
  identity_note: null,
  last_sweep_at: null,
  last_sweep_state: null,
  thresholds: {},
  audit: [run],
};

describe('CoveragePanel', () => {
  it('keeps the date of an earlier run on one line so a narrow table does not stack it', () => {
    const el = mountUi(CoveragePanel, { coverage });
    const cell = el.querySelector('tbody td');
    expect(cell?.querySelector('span.whitespace-nowrap')).not.toBeNull();
  });
});
