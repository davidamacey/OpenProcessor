<script lang="ts">
  /**
   * What "Send to project" would copy, as the server's dry run counted it: the photos the
   * project does not hold, the kept stills of the selected videos (a video is sent as the stills
   * that hold boxes), the objects of both, and what the rules or the trash leave out.
   */
  import Chip from '$components/ui/Chip.svelte';
  import { plural } from '$lib/format/plural';
  import { sentWords, type SendCounts } from '$lib/library/sendToProject';

  interface Props {
    counts: SendCounts;
    /** Whether the detected objects are sent with the photos. */
    includeItems: boolean;
  }
  let { counts, includeItems }: Props = $props();
</script>

<p class="text-body text-fg-1 tabular-nums" data-testid="send-counts">
  {sentWords(
    counts.photos,
    counts.stills,
    includeItems ? counts.items + counts.stillBoxes : null,
  )}
</p>
{#if includeItems && counts.classes.length > 0}
  <ul class="mt-2 flex flex-wrap gap-1.5" data-testid="send-classes">
    {#each counts.classes as c (c.class_name)}
      <li>
        <Chip tone="accent">{c.class_name} {c.count.toLocaleString()}</Chip>
      </li>
    {/each}
  </ul>
{/if}
{#if counts.stills > 0}
  <p class="mt-2 text-meta text-fg-2" data-testid="send-videos-note">
    A video is sent as its kept stills that hold boxes.
  </p>
{/if}
{#if counts.left > 0}
  <p class="mt-2 text-meta text-warn-text" data-testid="send-left-out">
    {plural(counts.left, 'photo')} left out by your rules.
  </p>
{/if}
{#if counts.trashed > 0}
  <p class="mt-2 text-meta text-warn-text" data-testid="send-left-out-trashed">
    {plural(counts.trashed, 'photo')} left out because
    {counts.trashed === 1 ? 'it is' : 'they are'} in the trash.
  </p>
{/if}
{#if counts.photos === 0 && counts.stills === 0}
  <p class="mt-2 text-meta text-warn-text">None of these photos can be sent.</p>
{/if}
