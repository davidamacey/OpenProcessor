<script lang="ts">
  /**
   * The kinds the memories list can be narrowed to, as the server counts them for the state on
   * screen: a chip each with its served label and count, and one to clear the choice.
   */
  import Chip from '$components/ui/Chip.svelte';
  import type { MemoryKindCount } from '$contracts/ts/libraryWire';
  import { formatCount } from '$lib/format/count';

  interface Props {
    kinds: MemoryKindCount[];
    /** The chosen kind, or null for all of them. */
    value: string | null;
    onselect: (kind: string | null) => void;
  }
  let { kinds, value, onselect }: Props = $props();
</script>

{#if kinds.length > 0}
  <div
    class="mb-4 flex flex-wrap items-center gap-2"
    role="group"
    aria-label="Memories by kind"
    data-testid="memory-kinds"
  >
    <Chip pressed={value === null} onclick={() => onselect(null)}>All kinds</Chip>
    {#each kinds as k (k.kind)}
      <Chip
        pressed={value === k.kind}
        onclick={() => onselect(value === k.kind ? null : k.kind)}
      >
        {k.label}
        <span class="tabular-nums">{formatCount(k.count)}</span>
      </Chip>
    {/each}
  </div>
{/if}
