<script lang="ts">
  /**
   * One photo of a compare: a deep-zoom stage, its number, and under it what the server said about
   * it (when it was taken, the facts that decide a keep, where the key `e` zooms to). The stage's
   * overlay slot is passed through, so the privacy layer of the viewer covers every pane the same
   * way. The pane draws and zooms; the compare view decides what follows what.
   */
  import type { Snippet } from 'svelte';
  import DeepZoomStage, {
    type StageOverlay,
  } from '$components/library/viewer/DeepZoomStage.svelte';
  import type { CompareMember } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { formatLocalTime } from '$lib/library/metadataFormat';
  import type { NormBox, Viewport } from '$lib/library/zoomPan';

  interface Props {
    member: CompareMember;
    /** 1 to 4: the number of the key that focuses the pane. */
    number: number;
    focused: boolean;
    /** Why the photo ranks where it does, when the compare was opened from a stack. */
    notes?: readonly string[];
    /** The label of the target the pane is zoomed to, or null while it shows the whole photo. */
    target: string | null;
    onfocus: () => void;
    onviewport: (viewport: Viewport) => void;
    ongesture: () => void;
    overlay?: Snippet<[StageOverlay, CompareMember]>;
  }
  let {
    member,
    number,
    focused,
    notes = [],
    target,
    onfocus,
    onviewport,
    ongesture,
    overlay,
  }: Props = $props();

  let stage: DeepZoomStage | undefined = $state();
  const levels = $derived(
    member.levels.map((l) => ({ ...l, url: resolveApiUrl(l.url) })),
  );

  export function fit(): void {
    stage?.show({ cx: 0.5, cy: 0.5, rel: 1 });
  }
  export function current(): Viewport | undefined {
    return stage?.current();
  }
  /** Shows a viewport at once, without telling `onviewport`. */
  export function show(viewport: Viewport): void {
    stage?.show(viewport);
  }
  /** True size on a box at once, without telling `onviewport`. */
  export function showFocus(box: NormBox): void {
    stage?.showFocus(box);
  }
  /** True size on a box, animated; the pane tells `onviewport` as it moves. */
  export function focus(box: NormBox): void {
    stage?.focus(box);
  }
</script>

{#snippet stageOverlay(o: StageOverlay)}
  {@render overlay?.(o, member)}
{/snippet}

<section
  class="flex min-h-0 min-w-0 flex-col rounded-card border bg-surface-1 max-md:min-w-full max-md:snap-center {focused
    ? 'border-accent'
    : 'border-line'}"
  aria-label="Photo {number}"
  data-testid="compare-pane"
  data-focused={focused}
>
  <!-- A press on the picture is the stage's (drag, wheel); the number chip is the pane's own button. -->
  <div class="relative min-h-0 flex-1" data-testid="compare-stage">
    <DeepZoomStage
      bind:this={stage}
      {levels}
      width={member.width}
      height={member.height}
      label="Photo {number}"
      {onviewport}
      {ongesture}
      overlay={stageOverlay}
    />
    <button
      type="button"
      class="absolute top-2 left-2 flex size-8 items-center justify-center rounded-full text-meta font-semibold touch:size-11 {focused
        ? 'bg-accent text-white'
        : 'bg-black/60 text-white hover:bg-black/75'}"
      aria-pressed={focused}
      aria-label="Focus photo {number}"
      data-testid="compare-focus"
      onclick={onfocus}
    >
      {number}
    </button>
    {#if target}
      <p
        class="absolute bottom-2 left-2 rounded-chip bg-surface-3 px-2 py-1 text-meta text-fg-1"
        role="status"
        data-testid="compare-target"
      >
        {target}
      </p>
    {/if}
  </div>
  <div class="shrink-0 space-y-1 border-t border-line px-3 py-2 text-meta">
    {#if member.taken}
      <p class="text-fg-3">{formatLocalTime(member.taken)}</p>
    {/if}
    {#if member.facts.length > 0}
      <ul
        class="flex flex-wrap gap-x-4 gap-y-0.5 text-fg-2"
        aria-label="Facts of photo {number}"
      >
        {#each member.facts as fact (fact.label)}
          <li title={fact.text}>
            <span class="text-fg-3">{fact.label}</span>
            <span class="tabular-nums">{fact.value}</span>
          </li>
        {/each}
      </ul>
    {/if}
    {#each notes as note, i (i)}
      <p class="text-fg-3">{note}</p>
    {/each}
  </div>
</section>
