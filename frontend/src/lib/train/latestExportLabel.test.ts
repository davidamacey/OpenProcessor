import { describe, expect, it } from 'vitest';
import { latestExportLabel, newerExportLeftImagesOut } from './trainDisplay';

describe('latestExportLabel', () => {
  it('names the newest export by its served time, never the symlink', () => {
    expect(latestExportLabel('2026-11-11T04:47:12Z')).toBe(
      'Latest export · 2026-11-11 04:47',
    );
  });
  it('does not call the current export the latest when a newer one left images out', () => {
    expect(latestExportLabel('2026-11-11T04:47:12Z', true)).toBe(
      'Last complete export · 2026-11-11 04:47 (a newer one left images out)',
    );
    expect(latestExportLabel(undefined, true)).toBe(
      'No complete export (the newest left images out)',
    );
  });
  it('a newer export left images out only when it is newer than the current one', () => {
    const at = (day: number, over: object = {}) => ({
      kind: 'yolo',
      export_name: `e${day}`,
      version_tag: '',
      is_current: false,
      exported_at: `2026-11-${day}T00:00:00Z`,
      ...over,
    });
    const current = at(11, { is_current: true });
    expect(newerExportLeftImagesOut([current, at(12, { images_not_copied: 3 })])).toBe(
      true,
    );
    expect(newerExportLeftImagesOut([current, at(10, { images_not_copied: 3 })])).toBe(
      false,
    );
    expect(newerExportLeftImagesOut([current, at(12, { images_not_copied: 0 })])).toBe(
      false,
    );
    expect(newerExportLeftImagesOut([at(12, { images_not_copied: 3 })])).toBe(true);
  });
  it('is just "Latest export" when no time is served', () => {
    expect(latestExportLabel(null)).toBe('Latest export');
    expect(latestExportLabel(undefined)).toBe('Latest export');
  });
});
