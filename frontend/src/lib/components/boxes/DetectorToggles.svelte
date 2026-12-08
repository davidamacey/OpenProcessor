<script lang="ts">
  /**
   * One switch per detector of the photo, to show or hide that detector's boxes. The names,
   * versions and counts are the served `detectors`; the choice lives in the shared
   * `detectorVisibilityStore`, so the overlay and the editor agree. Nothing to switch with fewer
   * than two detectors, so nothing is drawn then.
   */
  import Chip from '$components/ui/Chip.svelte';
  import { detectorVisibilityStore } from '$stores/detectorVisibility.svelte';
  import { detectorColorById } from '$lib/boxes/detectorColors';
  import type { DetectorView } from '$lib/types_images';

  interface Props {
    detectors: DetectorView[];
  }
  let { detectors }: Props = $props();
</script>

{#if detectors.length >= 2}
  <div
    class="flex flex-wrap items-center gap-1 pb-1"
    role="group"
    aria-label="Boxes by detector"
    data-testid="detector-toggles"
  >
    <span class="text-meta text-fg-3">Boxes from</span>
    {#each detectors as d (d.id)}
      {@const color = detectorColorById(detectors, d.id)}
      {@const shown = !detectorVisibilityStore.isHidden(d.id)}
      <Chip
        icon={shown ? 'eye' : 'eye-off'}
        pressed={shown}
        title={shown
          ? `Hide the boxes ${d.label} found`
          : `Show the boxes ${d.label} found`}
        onclick={() => detectorVisibilityStore.toggle(d.id)}
      >
        {#if color}
          <span
            class="size-2 shrink-0 rounded-full {color.dot}"
            aria-hidden="true"
            data-testid="detector-dot"
          ></span>
        {/if}
        {d.label} · {d.n_boxes.toLocaleString()}
      </Chip>
    {/each}
  </div>
{/if}
