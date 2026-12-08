/**
 * dq-queues cutover (2026-09-24): `POST {API_PREFIX}/train/preflight` adds
 * two new checks, `export_not_empty` and `export_generation` (a stale
 * export blocks). `TrainForm`'s preflight panel (`{#each preflight.checks
 * as c (c.name)}`, `TrainForm.svelte`) renders every check generically by
 * `name`/`severity`/`message` — no per-check-id branching — so a new check
 * id needs no component change, only proof that the existing generic
 * render actually surfaces it. Mount-based (Svelte 5 mount/unmount/
 * flushSync under jsdom), same harness as TrainForm.gpuPicker.test.ts.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { mount, unmount, flushSync } from 'svelte';
import TrainForm from './TrainForm.svelte';
import type { PreflightReport } from '$lib/types_train';

let target: HTMLDivElement;
let instance: unknown;

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'content-type': 'application/json' },
  });
}

function baseProps(preflight: PreflightReport | null) {
  return {
    datasetExport: { profile_name: null, export_name: 'v1' },
    profiles: [],
    presets: [],
    preflight,
    preflighting: false,
    starting: false,
    onPreflight: () => {},
    onStart: () => {},
    onStartCampaign: () => {},
  };
}

afterEach(() => {
  if (instance) {
    unmount(instance);
    instance = undefined;
  }
  target?.remove();
  vi.unstubAllGlobals();
});

describe('TrainForm — preflight panel renders new check ids generically', () => {
  it('renders the export_class_split_coverage check with its served per-class detail (OpenProcessor df01309)', () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse({ options: [], default: null })),
    );
    target = document.createElement('div');
    document.body.appendChild(target);
    instance = mount(TrainForm, {
      target,
      props: baseProps({
        blocked: true,
        summary: '1 check failed',
        checks: [
          {
            name: 'export_class_split_coverage',
            label: 'Class coverage per split',
            severity: 'block',
            message:
              '1 class(es) this run trains on are below the per-class minimum of 8 train / 2 val instance(s): widget_b (class 2): train=0, val=0.',
            detail: {
              classes: [
                {
                  class_id: 2,
                  class_name: 'widget_b',
                  train: 0,
                  val: 0,
                  test: 10,
                  missing_splits: ['train', 'val'],
                },
              ],
              judged_classes: 2,
              min_train_per_class: 8,
              min_val_per_class: 2,
            },
          },
        ],
      }),
    } as never);
    flushSync();

    expect(target.textContent).toContain('Class coverage per split');
    expect(target.textContent).toContain('widget_b (class 2): train=0, val=0');
    const detailsEl = target.querySelector('details');
    expect(detailsEl).toBeTruthy();
    expect(detailsEl?.textContent).toContain('widget_b');
    expect(detailsEl?.textContent).toContain('min_train_per_class');
  });

  it('renders export_not_empty and export_generation with their served severity/message, no special-casing needed', () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(jsonResponse({ options: [], default: null })),
    );
    target = document.createElement('div');
    document.body.appendChild(target);
    instance = mount(TrainForm, {
      target,
      props: baseProps({
        blocked: true,
        summary: '2 checks failed',
        checks: [
          {
            name: 'export_not_empty',
            label: 'Export has objects',
            severity: 'block',
            message: 'export has 0 eligible items',
          },
          {
            name: 'export_generation',
            label: 'Export is current',
            severity: 'block',
            message: 'export is stale against the current index',
          },
        ],
      }),
    } as never);
    flushSync();

    expect(target.textContent).toContain('Export has objects');
    expect(target.textContent).toContain('export has 0 eligible items');
    expect(target.textContent).toContain('Export is current');
    expect(target.textContent).toContain('export is stale against the current index');
  });
});
