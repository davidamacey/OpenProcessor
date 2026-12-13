<script lang="ts">
  /**
   * One memory in the list: its cover, title and a line of facts, as a link to its page, with a
   * "New" mark until the list route has shown it once, "Still collecting" while it waits for
   * photos and the served count of photos that could join it. The card itself is the
   * collection card.
   */
  import CollectionCard from '$components/library/collections/CollectionCard.svelte';
  import Badge from '$components/ui/Badge.svelte';
  import type { MemoryCard } from '$contracts/ts/libraryWire';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { plural } from '$lib/format/plural';
  import { memoryLine } from './memoryText';
  import { STAGE_DRAFT, STAGE_WORDS } from './memoryWords';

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
    redact={memory.redact}
    redactPending={memory.redact_pending}
    icon="memories"
    testid="memory-link"
  />
  {#if memory.is_new || memory.stage === STAGE_DRAFT || memory.n_new_photos > 0}
    <span
      class="pointer-events-none absolute left-2 top-2 flex flex-col items-start gap-1"
      data-testid="memory-marks"
    >
      {#if memory.is_new}
        <span class="rounded-full bg-surface-1" data-testid="memory-new">
          <Badge tone="accent">New</Badge>
        </span>
      {/if}
      {#if memory.stage === STAGE_DRAFT}
        <span class="rounded-full bg-surface-1" data-testid="memory-collecting">
          <Badge tone="info">{STAGE_WORDS[STAGE_DRAFT]}</Badge>
        </span>
      {/if}
      {#if memory.n_new_photos > 0}
        <span class="rounded-full bg-surface-1" data-testid="memory-new-photos">
          <Badge tone="success">{plural(memory.n_new_photos, 'new photo')}</Badge>
        </span>
      {/if}
    </span>
  {/if}
</div>
