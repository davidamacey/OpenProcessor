<script lang="ts">
  /**
   * One memory in the list: its cover, title and a line of facts, as a link to its page, with a
   * "New" mark until the list route has shown it once. The card itself is the collection card.
   */
  import CollectionCard from '$components/library/collections/CollectionCard.svelte';
  import Badge from '$components/ui/Badge.svelte';
  import type { MemoryCard } from '$contracts/ts/libraryWire';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { memoryLine } from './memoryText';

  interface Props {
    memory: MemoryCard;
  }
  let { memory }: Props = $props();
</script>

<div class="relative min-w-0" data-testid="memory-card" data-memory-id={memory.memory_id}>
  <CollectionCard
    href={libraryHref(`/library/memories/${encodeURIComponent(memory.memory_id)}`)}
    title={memory.title}
    detail={memoryLine(memory)}
    coverUrl={memory.cover_url}
    icon="memories"
    testid="memory-link"
  />
  {#if memory.is_new}
    <span
      class="pointer-events-none absolute left-2 top-2 rounded-full bg-surface-1"
      data-testid="memory-new"
    >
      <Badge tone="accent">New</Badge>
    </span>
  {/if}
</div>
