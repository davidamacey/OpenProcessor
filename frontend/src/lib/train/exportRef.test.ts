import { describe, expect, it } from 'vitest';
import { refKey, refOfDataset } from './exportRef';
import { datasetLabel } from './trainDisplay';
import type { ExportDataset } from '$lib/types_export';

const row = (over: Partial<ExportDataset>): ExportDataset => ({
  kind: 'single_class',
  export_name: '20260924T211523Z',
  version_tag: 'v1',
  is_current: false,
  ...over,
});

describe('export refs', () => {
  it('names a single-class version by profile and folder, a multi-class one by folder', () => {
    expect(refOfDataset(row({ profile_name: 'widgets' }))).toEqual({
      profile_name: 'widgets',
      export_name: '20260924T211523Z',
    });
    expect(refOfDataset(row({ kind: 'yolo' }))).toEqual({
      profile_name: null,
      export_name: '20260924T211523Z',
    });
  });

  it('keeps two profiles that hold the same version name apart', () => {
    const a = refKey(refOfDataset(row({ profile_name: 'widgets' })));
    const b = refKey(refOfDataset(row({ profile_name: 'gadgets' })));
    expect(a).toBe('widgets/20260924T211523Z');
    expect(b).toBe('gadgets/20260924T211523Z');
    expect(a).not.toBe(b);
  });

  it('has no key for no export', () => {
    expect(refKey(null)).toBe('');
  });

  it('says in the picker how many images an export left out', () => {
    expect(datasetLabel(row({ image_count: 5, images_not_copied: 2 }))).toContain(
      '(5 imgs · 2 left out',
    );
    expect(datasetLabel(row({ image_count: 5, images_not_copied: 0 }))).not.toContain(
      'left out',
    );
  });

  it('shows the served folder name in the picker, never a path', () => {
    expect(datasetLabel(row({ image_count: 5 }))).toContain('20260924T211523Z (5 imgs');
  });
});
