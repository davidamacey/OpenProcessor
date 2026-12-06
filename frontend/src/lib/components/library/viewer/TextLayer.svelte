<script lang="ts">
  /**
   * The text of a photo, over the photo: each served line is transparent, selectable text laid
   * on its box, so the mouse selects it as on a page and the browser copies it. The keys work
   * line by line: Arrow Up and Down move between the lines, Space picks or drops the line, and
   * Ctrl+C copies the picked lines (the active one when none is picked) and says how many; with
   * no line chosen by key, Ctrl+C is left to the browser, which copies the mouse selection.
   * Every line is text, never markup. The lines are read when the layer opens.
   */
  import { SvelteSet } from 'svelte/reactivity';
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PhotoTextLine } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getPhotoTextLines } from '$lib/api_libraryViewer';
  import {
    copiedText,
    lineStyle,
    nextActive,
  } from '$lib/components/library/viewer/textLines';
  import { plural } from '$lib/format/plural';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    imageId: string;
    /** The size of the picture in pixels: the glyphs follow the zoom. */
    width: number;
    height: number;
  }
  let { imageId, width, height }: Props = $props();

  let lines = $state<PhotoTextLine[]>([]);
  let phase = $state<'loading' | 'ready' | 'failed'>('loading');
  let failure = $state('');
  let attempt = $state(0);
  let active = $state<number | null>(null);
  const picked = new SvelteSet<number>();

  $effect(() => {
    void attempt;
    const id = imageId;
    const ctrl = new AbortController();
    phase = 'loading';
    active = null;
    picked.clear();
    getPhotoTextLines(id, ctrl.signal).then(
      (res) => {
        lines = [...res.lines].sort((a, b) => a.seq - b.seq);
        phase = 'ready';
      },
      (e) => {
        if (ctrl.signal.aborted) return;
        failure = apiErrorText(e);
        phase = 'failed';
      },
    );
    return () => ctrl.abort();
  });

  // A line is stretched sideways to the width of its box, as the page of a PDF does, so the
  // selected text sits exactly under the printed text.
  function fit(node: HTMLElement, _size: unknown) {
    const apply = () => {
      node.style.transform = '';
      const natural = node.offsetWidth;
      const box = node.parentElement ? node.getBoundingClientRect().width : 0;
      if (natural > 0 && box > 0) node.style.transform = `scaleX(${box / natural})`;
    };
    apply();
    return { update: apply };
  }

  function toggle(seq: number): void {
    if (!picked.delete(seq)) picked.add(seq);
  }

  async function copy(): Promise<void> {
    const { text, count } = copiedText(lines, picked, active);
    if (count === 0) return;
    try {
      await navigator.clipboard.writeText(text);
      toastStore.success(`Copied ${plural(count, 'line')}`);
    } catch {
      toastStore.error('The text could not be copied. Select it and press Ctrl+C.');
    }
  }

  function onkeydown(e: KeyboardEvent): void {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      active = nextActive(active, lines.length, e.key === 'ArrowDown' ? 1 : -1);
    } else if (e.key === ' ' && active !== null) {
      toggle(lines[active]!.seq);
    } else if (
      (e.ctrlKey || e.metaKey) &&
      e.key.toLowerCase() === 'c' &&
      copiedText(lines, picked, active).count > 0
    ) {
      void copy();
    } else {
      return;
    }
    e.preventDefault();
    e.stopPropagation();
  }

  // A mouse selection is copied by the browser; the toast counts the lines of the copied text.
  function oncopy(): void {
    const copied = window.getSelection()?.toString() ?? '';
    const count = copied.split('\n').filter((l) => l.trim() !== '').length;
    if (count > 0) toastStore.success(`Copied ${plural(count, 'line')}`);
  }
</script>

{#if phase === 'loading'}
  <div
    class="absolute inset-x-0 top-2 flex justify-center"
    role="status"
    data-testid="text-loading"
  >
    <Skeleton lines={1} class="w-48" />
  </div>
{:else if phase === 'failed'}
  <div
    class="absolute inset-x-0 top-2 mx-auto flex w-fit max-w-full flex-wrap items-center gap-2 rounded-card border border-danger-line bg-danger-soft px-3 py-2 text-body text-danger-text"
    role="alert"
    data-testid="text-failed"
  >
    <span>{failure}</span>
    <Button
      size="sm"
      icon="refresh-cw"
      data-testid="text-retry"
      onclick={() => attempt++}
    >
      Try again
    </Button>
  </div>
{:else if lines.length === 0}
  <p
    class="absolute inset-x-0 top-2 mx-auto w-fit rounded-card bg-surface-3 px-3 py-1.5 text-body text-fg-1"
    role="status"
    data-testid="text-empty"
  >
    No text was found in this photo.
  </p>
{:else}
  <div
    class="absolute inset-0 cursor-text focus-visible:outline-2 focus-visible:outline-accent"
    role="listbox"
    aria-label="Text in the photo. Arrow keys move between lines, Space picks a line, Control and C copies."
    aria-multiselectable="true"
    aria-activedescendant={active === null
      ? undefined
      : `text-line-${lines[active]?.seq}`}
    tabindex="0"
    data-testid="text-layer"
    {onkeydown}
    {oncopy}
  >
    {#each lines as line, i (line.seq)}
      <span
        class="absolute origin-left leading-none whitespace-pre text-transparent selection:bg-accent-soft {active ===
        i
          ? 'outline-2 outline-accent'
          : ''} {picked.has(line.seq) ? 'bg-accent-soft' : ''}"
        style={Object.entries(lineStyle(line, height))
          .map(([k, v]) => `${k}:${v}`)
          .join(';')}
        id="text-line-{line.seq}"
        role="option"
        aria-selected={picked.has(line.seq)}
        data-testid="text-line"
        data-target-size="drawn"
        data-picked={picked.has(line.seq)}
        use:fit={width + height}
      >
        {line.text}
      </span>
    {/each}
  </div>
  <span class="sr-only" aria-live="polite">
    {picked.size > 0 ? `${plural(picked.size, 'line')} picked` : ''}
  </span>
{/if}
