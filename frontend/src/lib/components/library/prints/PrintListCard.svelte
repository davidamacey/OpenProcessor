<script lang="ts">
  /**
   * One document in the list: its cover, title and a line of facts (the served kind label, profile and page size, the
   * page and photo counts and when it was made, so documents with one title tell apart), as a link to its editor. A document still being laid out, one whose layout
   * failed and the state of its newest export are marked on the cover.
   */
  import CollectionCard from '$components/library/collections/CollectionCard.svelte';
  import Badge from '$components/ui/Badge.svelte';
  import type { PrintCard } from '$contracts/ts/libraryWire';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { OUTPUT_MARKS, STATE_MARKS, kindIcon } from './printWords';

  interface Props {
    print: PrintCard;
    /** The served label of the document's kind; the wire's own word when the list has none. */
    kindLabel: string;
  }
  let { print, kindLabel }: Props = $props();

  const marks = $derived(
    [
      STATE_MARKS[print.state],
      print.output_status ? OUTPUT_MARKS[print.output_status] : undefined,
    ].filter((m) => m !== undefined),
  );
</script>

<div class="relative min-w-0" data-testid="print-card" data-print-id={print.print_id}>
  <CollectionCard
    href={libraryHref(`/library/prints/${encodeURIComponent(print.print_id)}`)}
    title={print.title}
    detail="{kindLabel}, {print.profile_title}, {print.page_size_title}, {plural(
      print.page_count,
      'page',
    )}, {plural(print.photo_count, 'photo')}, made {formatInstant(print.created_at)}"
    coverUrl={print.cover_url}
    redact={print.redact}
    redactPending={print.redact_pending}
    icon={kindIcon(print.kind)}
    testid="print-link"
  />
  {#if marks.length > 0}
    <span
      class="pointer-events-none absolute left-2 top-2 flex flex-col items-start gap-1"
      data-testid="print-card-marks"
    >
      {#each marks as mark (mark.text)}
        <span class="rounded-full bg-surface-1">
          <Badge tone={mark.tone}>{mark.text}</Badge>
        </span>
      {/each}
    </span>
  {/if}
</div>
