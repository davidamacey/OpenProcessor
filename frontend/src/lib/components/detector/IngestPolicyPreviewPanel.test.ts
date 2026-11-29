import { afterEach, describe, expect, it } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import type { IngestPolicyEditor } from '$lib/detector/ingestPolicyController.svelte';
import IngestPolicyPreviewPanel from './IngestPolicyPreviewPanel.svelte';

let target: HTMLDivElement | undefined;
let instance: ReturnType<typeof mount> | undefined;

afterEach(() => {
  if (instance) unmount(instance);
  target?.remove();
  instance = undefined;
});

function render(): void {
  const editor = {
    preview: {
      total_items: 10,
      scanned: 10,
      truncated: false,
      would_embed: 4,
      would_not_embed: 6,
      embedded_because_labeled: 0,
      estimated_vector_mb: 0.1,
      by_class: [
        {
          name: 'cell_phone',
          display_name: 'Cell phone',
          would_embed: 4,
          would_not_embed: 6,
        },
      ],
    },
    previewError: null,
    previewStale: false,
    previewing: false,
  } as unknown as IngestPolicyEditor;
  target = document.createElement('div');
  document.body.appendChild(target);
  instance = mount(IngestPolicyPreviewPanel, { target, props: { editor } });
  flushSync();
}

describe('IngestPolicyPreviewPanel', () => {
  it('names each class by its served display name, never by its id', () => {
    render();
    const text = target!.textContent ?? '';
    expect(text).toContain('Cell phone');
    expect(text).not.toContain('cell_phone');
  });
});
