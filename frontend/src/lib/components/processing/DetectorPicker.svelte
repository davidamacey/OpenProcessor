<script lang="ts">
  /**
   * Which object detector a library's videos use and which of its classes are kept. The
   * detectors, their labels, their class names and which one is the server default are all
   * served; a pick or a chip only asks the editor for a preview. No chip on keeps every class.
   */
  import MoreDetectorsNote from '$components/detector/MoreDetectorsNote.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import type { DetectorOption } from '$contracts/ts/curationWire';

  interface Props {
    detectors: DetectorOption[];
    /** The detector named by the choice; null runs the served default. */
    detector: string | null;
    /** The class names kept; empty keeps every class. */
    classes: string[];
    /** The served list was cut at its bound. */
    moreNotListed?: boolean;
    disabled?: boolean;
    onpick: (model: string) => void;
    onclass: (name: string, on: boolean) => void;
  }
  let {
    detectors,
    detector,
    classes,
    moreNotListed = false,
    disabled = false,
    onpick,
    onclass,
  }: Props = $props();
  const selectId = $props.id();

  const active = $derived(
    detectors.find((d) => d.model === detector) ?? detectors.find((d) => d.default),
  );
</script>

<div class="flex flex-col gap-2" data-testid="detector-picker">
  <label class="self-start text-body text-fg-1" for={selectId}>Detector</label>
  <select
    id={selectId}
    class="select-sm self-start"
    value={active?.model}
    {disabled}
    data-testid="detector-select"
    onchange={(e) => onpick(e.currentTarget.value)}
  >
    {#each detectors as d (d.model)}
      <option value={d.model}>{d.label}{d.default ? ' (default)' : ''}</option>
    {/each}
  </select>
  {#if moreNotListed}
    <MoreDetectorsNote />
  {/if}
  {#if active && active.classes.length > 0}
    <div class="flex flex-col gap-1">
      <span class="text-meta text-fg-2" id="{selectId}-classes">
        Classes to keep. None chosen keeps every class.
      </span>
      <ul
        class="flex flex-wrap gap-1"
        aria-labelledby="{selectId}-classes"
        data-testid="detector-classes"
      >
        {#each active.classes as name (name)}
          <li>
            <Chip
              pressed={classes.includes(name)}
              {disabled}
              onclick={() => onclass(name, !classes.includes(name))}
            >
              {name}
            </Chip>
          </li>
        {/each}
      </ul>
    </div>
  {/if}
</div>
