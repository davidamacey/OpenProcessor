import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { describe, expect, it } from 'vitest';

/**
 * Regression test for the stale /export page cleanup (2026-09): the page
 * used to render a "Training command" panel telling the operator to run
 * a `train_medium.sh` shell script — a script
 * path that no longer exists, predating the real `/train` cockpit that now
 * fully replaces this workflow. This is a static source-scan (no
 * @testing-library/svelte in this repo — see clusterMoveRace.test.ts /
 * reviewFilterConsistency.test.ts for the established precedent) proving:
 * the stale panel is gone, a `/train` link points the operator to the real
 * next step, and the registry download buttons are gated on the served
 * `GET {API_PREFIX}/export/datasets` availability flag (m15, 2026-09-24
 * interactive pass — see exportDatasetRows.test.ts for the behavioral
 * coverage of the gating logic itself, `hasCurrentMulticlassExport()`).
 */
const here = path.dirname(fileURLToPath(import.meta.url));
const lib = path.resolve(here, '../../../../lib');
// Every file the /export page is made of: the page, its controllers and sections.
const pageFiles = [
  path.resolve(here, './+page.svelte'),
  path.resolve(lib, 'export/exportRunController.svelte.ts'),
  path.resolve(lib, 'export/freezeHoldoutController.svelte.ts'),
  ...[
    'HoldoutStatusCard',
    'ExportClassTable',
    'ExportControls',
    'ExportRunModal',
    'FreezeHoldoutModal',
  ].map((c) => path.resolve(lib, `components/export/${c}.svelte`)),
];
const all = pageFiles.map((f) => readFileSync(f, 'utf-8')).join('\n');
// The registry downloads and the /train link live in the export controls section.
const src = readFileSync(
  path.resolve(lib, 'components/export/ExportControls.svelte'),
  'utf-8',
);

describe('export page: stale training-command panel removed', () => {
  it('no longer references the dead train_medium.sh script path', () => {
    expect(all).not.toMatch(/train_medium\.sh/);
  });

  it('has no leftover "Training command" heading', () => {
    expect(all).not.toMatch(/Training command/);
  });

  it('has no leftover copyCommand/trainingCommand helpers', () => {
    expect(all).not.toMatch(/trainingCommand/);
    expect(all).not.toMatch(/copyCommand/);
    expect(all).not.toMatch(/totalImagesTraining/);
  });

  it('links the operator to /train as the next step', () => {
    expect(src).toMatch(/<a\s+href=\{resolve\(projectHref\('\/train'\)\)\}/);
  });
});

describe('export page: registry download buttons gated on the served dataset list (m15)', () => {
  // The three downloads exist only while the served list holds a current export; with none, the
  // page says so in words instead of drawing disabled buttons that look like the real ones.
  const shown = src.slice(
    src.indexOf('{#if hasMulticlassExport}'),
    src.indexOf('{:else}', src.indexOf('{#if hasMulticlassExport}')),
  );

  it.each([
    ["getClassRegistryUrl(), 'class_registry.json'"],
    ["getDataYamlUrl(), 'data.yaml'"],
    ["getManifestUrl(), 'manifest.json'"],
  ])('%s is offered only when a current multi-class export exists', (marker) => {
    expect(shown).toContain(marker);
    expect(src.indexOf(marker)).toBe(
      src.indexOf(marker, src.indexOf('{#if hasMulticlassExport}')),
    );
  });

  it('says what is missing instead of showing disabled buttons', () => {
    expect(src).toContain('Nothing to download until a training set has been exported.');
    expect(src).not.toMatch(/disabled=\{!hasMulticlassExport\}/);
    expect(src).not.toContain('(yolo)');
  });

  it('no longer gates any of the three on the shared export-job-status slot', () => {
    expect(all).not.toMatch(/disabled=\{(run\.)?exportState\?\.status !== 'success'\}/);
  });
});
