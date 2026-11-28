/**
 * Static source scan for the `/settings` deployment-defaults admin
 * page (curation settings UI plan §6.4).
 * This repo has no `@testing-library/svelte` harness (see
 * `StrategyBar.test.ts`/`AssistScopeBar.test.ts`'s header), so this
 * asserts the wiring a reviewer would check by eye.
 */

import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const here = path.dirname(fileURLToPath(import.meta.url));
const view = readFileSync(path.resolve(here, './+page.svelte'), 'utf-8');
// The save / clear flow lives in the editor controller the page composes.
const editorSrc = readFileSync(
  path.resolve(here, '../../../../lib/curationSettingsEditor.svelte.ts'),
  'utf-8',
);
const src = view + editorSrc;

describe('/settings deployment-defaults page', () => {
  it('never calls addEventListener — pointer-only, no third global keydown listener', () => {
    expect(src).not.toMatch(/addEventListener/);
  });

  it('imports settableAxes/advisoryAxes/axisOptions/effectiveDefaultId from $lib/curationSettings', () => {
    const importBlocks = [
      ...src.matchAll(
        /import\s*(?:type\s*)?\{([^}]*)\}\s*from\s*['"]\$lib\/curationSettings['"]/gs,
      ),
    ];
    expect(importBlocks.length).toBeGreaterThan(0);
    const names = importBlocks.map((m) => m[1]).join(',');
    expect(names).toMatch(/settableAxes/);
    expect(names).toMatch(/advisoryAxes/);
    expect(names).toMatch(/axisOptions/);
    expect(names).toMatch(/effectiveDefaultId/);
  });

  it('contains no hardcoded axis-id comparison — iterates the SETTINGS_AXES table instead', () => {
    expect(src).not.toMatch(/['"]cluster['"]\s*===/);
    expect(src).not.toMatch(/['"]sort['"]\s*===/);
    expect(src).not.toMatch(/tab === 'sort'/);
  });

  it('every axis select is named by the axis label (a bare select has no accessible name)', () => {
    const idx = src.indexOf('<select');
    expect(idx).toBeGreaterThan(-1);
    expect(src.slice(idx, src.indexOf('>', idx))).toMatch(/aria-label=\{copy\.label\}/);
    expect(src.match(/<select/g)).toHaveLength(1);
  });

  it('contains no inline status filter', () => {
    expect(src).not.toMatch(/status === 'stable'/);
  });

  it('renders the advisory section behind an availability check', () => {
    expect(src).toMatch(/\{#if advisoryVisible\}/);
  });

  it('the advisory branch contains no <select and no Save button', () => {
    const start = src.indexOf('Not settable on this backend');
    expect(start).toBeGreaterThan(-1);
    const sectionCloseIdx = src.indexOf('{/if}', start);
    const slice = src.slice(start, sectionCloseIdx === -1 ? undefined : sectionCloseIdx);
    expect(slice).toMatch(/Not settable on this backend/);
    expect(slice).not.toMatch(/<select/);
    expect(slice).not.toMatch(/>\s*Save\s*</);
  });

  it('the deployment-wide banner copy is present', () => {
    expect(src).toMatch(/apply to every project/);
    expect(src).toMatch(/no\s+undo/);
  });

  it('calls strategiesStore.reset() somewhere after a save', () => {
    expect(src).toMatch(/strategiesStore\.reset\(\)/);
  });

  it("calls keyboardStore.setScope('settings')", () => {
    expect(src).toMatch(/keyboardStore\.setScope\('settings'\)/);
  });

  it('contains no bare /curation literal', () => {
    expect(src).not.toMatch(/(?:['"`]|\})\/curation(?:[/'"`]|\$)/);
  });

  it('renders a Clear control wired to curationSettingsStore.clearDefault, gated on `pinned`', () => {
    expect(src).toMatch(/>\s*Clear\s*<|Clear(?:ing…)?/);
    expect(src).toMatch(/disabled=\{!pinned/);
    expect(src).toMatch(/clearDefault/);
  });

  it('the advisory branch still contains no Clear button', () => {
    const start = src.indexOf('Not settable on this backend');
    expect(start).toBeGreaterThan(-1);
    const sectionCloseIdx = src.indexOf('{/if}', start);
    const slice = src.slice(start, sectionCloseIdx === -1 ? undefined : sectionCloseIdx);
    expect(slice).toMatch(/Not settable on this backend/);
    expect(slice).not.toMatch(/>\s*Clear\s*</);
  });

  // m10 (2026-09-24 interactive pass): the select used to offer every
  // axis option with no signal a 0-coverage sort is offered unmarked.
  // `hasFieldCoverage()` itself is behaviorally covered (mutation-tested)
  // in strategies.availability.test.ts — this checks the page actually calls it rather
  // than re-deriving the predicate inline.
  it('marks zero-coverage options via the shared hasFieldCoverage predicate, not an inline check', () => {
    expect(src).toMatch(/hasFieldCoverage/);
    expect(src).toMatch(/from\s*['"]\$lib\/strategies['"]/);
    expect(src).toMatch(/coverageOf\(\s*opt\s*,?\s*\)/);
    expect(src).not.toMatch(/field_coverage\s*===\s*0/);
  });

  it('the option label appends " · no coverage yet" exactly when coverageOf(opt) is false, not true', () => {
    // Pins the ternary's branch order — a flipped `? '' : '…'` would
    // label every *covered* option as having no data instead.
    expect(src).toMatch(
      /coverageOf\(opt\)\s*\n?\s*\?\s*''\s*\n?\s*:\s*'\s*·\s*no coverage yet'/,
    );
  });

  it('shows an explicit 0-coverage warning gated on !coverageOf(selectedOpt), not coverageOf(selectedOpt)', () => {
    expect(src).toMatch(/!coverageOf\(selectedOpt\)/);
    expect(src).toMatch(/0 coverage/);
  });
});
