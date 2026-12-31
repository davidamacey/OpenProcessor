import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import { MULTI_CLASS } from '$lib/train/trainDatasetController.svelte';
import TrainDatasetSection from './TrainDatasetSection.svelte';

const dataset = (kind: string) =>
  ({
    datasetKind: kind,
    datasetExportAvailable: true,
    datasetExportSpec: {
      datasetKind: 'widget_tags',
      label: 'Widget tags',
      singleClass: true,
      blurb: '',
    },
    kindDatasets: [],
    datasetExport: null,
    selectDatasetKind: () => {},
  }) as never;

describe('TrainDatasetSection kind picker', () => {
  it('exposes which dataset kind is chosen as a radio state', () => {
    const el = mountUi(TrainDatasetSection, {
      dataset: dataset(MULTI_CLASS),
      exporter: {} as never,
    });
    const group = el.querySelector('[role="radiogroup"]')!;
    const radios = [...group.querySelectorAll<HTMLElement>('[role="radio"]')];
    expect(radios.map((r) => r.getAttribute('aria-checked'))).toEqual(['true', 'false']);
    expect(radios[0]!.textContent).toContain('Multi-class');
  });
});

describe('TrainDatasetSection with nothing exported', () => {
  it('says nothing about an export path: the empty state of the page carries that', () => {
    const el = mountUi(TrainDatasetSection, {
      dataset: { ...(dataset(MULTI_CLASS) as object), datasetMessage: null } as never,
      exporter: {} as never,
    });
    expect(el.textContent).not.toContain('/export');
    expect(el.textContent).not.toContain('Loading');
    expect(el.textContent).not.toContain('No frozen export');
  });
});

describe('TrainDatasetSection with a newer export that left images out', () => {
  it('does not call the current export the latest one', () => {
    const version = (export_name: string, over: object) => ({
      kind: 'yolo',
      export_name,
      version_tag: '',
      is_current: false,
      ...over,
    });
    const el = mountUi(TrainDatasetSection, {
      dataset: {
        ...(dataset(MULTI_CLASS) as object),
        kindDatasets: [
          version('new', { exported_at: '2026-11-12T00:00:00Z', images_not_copied: 2 }),
          version('old', { exported_at: '2026-11-11T00:00:00Z', is_current: true }),
        ],
      } as never,
      exporter: {} as never,
    });
    expect(el.querySelector('select option')!.textContent).toContain(
      'Last complete export · 2026-11-11 00:00 (a newer one left images out)',
    );
  });
});
