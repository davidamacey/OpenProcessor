import { describe, expect, it } from 'vitest';
import { mountUi } from '$lib/test/mountUi';
import type { EmbeddingSpaceView } from '$lib/types_embeddingSpaces';
import EmbeddingSpacesTable from './EmbeddingSpacesTable.svelte';

const space = (over: Partial<EmbeddingSpaceView> = {}): EmbeddingSpaceView => ({
  space_key: 'pe_core_v1_1024',
  target_label: 'Item',
  display_name: 'PE Core, 1024 numbers',
  encoder_name: 'PE Core, version 1',
  role_label: 'In use',
  status_label: 'Ready',
  target: 'item',
  model_key: 'pe_core',
  model_version: 1,
  dim: 1024,
  dim_label: '1,024 numbers',
  role: 'primary',
  status: 'ready',
  ready_at: null,
  ready_at_note: 'Day not recorded',
  docs_with_vector: 0,
  docs_with_vector_label: '0 vectors',
  build_note: 'No build has run, so no photo has a vector here yet.',
  run_id: null,
  run_mode: null,
  run_status: null,
  ...over,
});

const render = (spaces: EmbeddingSpaceView[]): HTMLElement =>
  mountUi(EmbeddingSpacesTable, {
    state: { runOf: () => null, isFollowing: () => false },
    target: 'item',
    targetLabel: 'Item',
    spaces,
    onaction: () => {},
    onevaluation: () => {},
  });

describe('EmbeddingSpacesTable', () => {
  it('shows the served count with its unit and the served meaning of no build', () => {
    const el = render([space()]);
    expect(el.textContent).toContain('0 vectors');
    expect(el.querySelector('[data-testid="build-note"]')!.textContent).toContain(
      'No build has run, so no photo has a vector here yet.',
    );
  });

  it('invents no words for a space whose server served no note', () => {
    const el = render([space({ build_note: null })]);
    expect(el.querySelector('[data-testid="build-note"]')).toBeNull();
    expect(el.textContent).not.toContain('No build yet');
  });

  it('stacks until the container is 80rem wide, so no column is clipped beside the nav', () => {
    const el = render([space()]);
    const table = el.querySelector('table')!;
    expect(table.className).toContain('@max-7xl:block');
    expect(table.className).not.toContain('@max-4xl:block');
  });
});
