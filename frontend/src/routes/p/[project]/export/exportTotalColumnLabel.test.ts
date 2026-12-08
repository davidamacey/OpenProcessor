/**
 * The /export half of the Total-column labeling fix: /export's per-class
 * count is every crop with that class_id, not the /classes cluster bucket
 * size. See src/routes/p/[project]/classes/classesTotalColumnLabel.test.ts
 * for the /classes half.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const here = path.dirname(fileURLToPath(import.meta.url));
const src = readFileSync(
  path.resolve(here, '../../../../lib/components/export/ExportClassTable.svelte'),
  'utf-8',
);

describe('the /export Total column is labeled as the labeled (class_id) count', () => {
  it('the column header says "Labeled", not a bare "Total"', () => {
    expect(src).toMatch(/id: 'count',\s*label: 'Labeled'/);
  });

  it('carries a tooltip distinguishing it from the sidebar/classes Total column', () => {
    const idx = src.indexOf("label: 'Labeled'");
    const after = src.slice(idx, idx + 400);
    expect(after).toMatch(/can differ from the Classes page/);
  });
});
