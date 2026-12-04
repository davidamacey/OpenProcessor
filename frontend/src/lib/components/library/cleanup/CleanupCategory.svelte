<script lang="ts">
  /**
   * One clean-up category: its served title, how many, how many bytes, the space emptying the
   * trash frees and, apart, the space that is only moved aside (which still takes room), the
   * served sentence that says both, and the way into its list. "Keep the best" is offered for
   * near copies, the one category a merge acts on, and only while there is something to merge.
   */
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import Card from '$components/ui/Card.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { CleanupCategory } from '$contracts/ts/libraryWire';
  import { formatBytes } from '$lib/format/bytes';
  import { formatTotal } from '$lib/format/count';
  import { listOf } from './categoryLink';

  interface Props {
    category: CleanupCategory;
    /** Opens the list of repeated files. */
    onfiles: () => void;
    /** Opens the merge for near copies. */
    onmerge: () => void;
  }
  let { category, onfiles, onmerge }: Props = $props();

  const list = $derived(listOf(category));
  const count = $derived(
    formatTotal(category.count, category.count_capped, category.count_unknown),
  );
</script>

<Card data-testid="cleanup-category" data-kind={category.kind}>
  <div class="flex flex-col gap-3">
    <div class="flex items-baseline justify-between gap-3">
      <h2 class="min-w-0 text-title font-semibold text-fg-1">{category.title}</h2>
      <p
        class="text-h1 font-semibold tabular-nums text-fg-1"
        data-testid="category-count"
      >
        {count}
      </p>
    </div>
    <dl class="grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 text-body text-fg-2">
      <dt>Holds</dt>
      <dd class="text-right tabular-nums text-fg-1" data-testid="category-bytes">
        {formatBytes(category.bytes)}
      </dd>
      <dt>Emptying the trash frees</dt>
      <dd class="text-right tabular-nums text-fg-1" data-testid="category-freed">
        {formatBytes(category.bytes_freed)}
      </dd>
      {#if category.bytes_moved > 0}
        <dt>Moved aside, still taking room</dt>
        <dd class="text-right tabular-nums text-fg-1" data-testid="category-moved">
          {formatBytes(category.bytes_moved)}
        </dd>
      {/if}
    </dl>
    <p class="text-meta text-fg-2" data-testid="category-sentence">{category.sentence}</p>
    <div class="flex flex-wrap items-center gap-2">
      {#if category.kind === 'near_copies' && (category.count > 0 || category.count_capped || category.count_unknown)}
        <Button
          variant="primary"
          icon="merge"
          class="touch:min-h-11"
          data-testid="category-merge"
          onclick={onmerge}
        >
          Keep the best
        </Button>
      {/if}
      {#if list?.kind === 'timeline'}
        <a
          class="btn touch:min-h-11"
          href={resolve(list.href as '/')}
          data-testid="category-open"
        >
          <Icon name="library" size={16} />
          Show these photos
        </a>
      {:else if list?.kind === 'files'}
        <Button class="touch:min-h-11" data-testid="category-files" onclick={onfiles}>
          Show the files
        </Button>
      {/if}
    </div>
  </div>
</Card>
