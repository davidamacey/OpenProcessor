<script lang="ts">
  /**
   * The files on the person's folders that repeat a stored photo: where each one is, how big,
   * and a way to copy the list. These are the person's own files; nothing here removes them, and
   * the served sentence says so. Long paths truncate in the middle with the whole path as the
   * tooltip.
   */
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import VirtualRows from '$components/ui/VirtualRows.svelte';
  import type { DuplicateFile } from '$contracts/ts/libraryWire';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import { getDuplicateFiles } from '$lib/api_libraryTidy';
  import { formatBytes } from '$lib/format/bytes';
  import { shownOfTotal } from '$lib/format/count';
  import { plural } from '$lib/format/plural';
  import { listKey } from '$lib/listCache';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    onclose: () => void;
  }
  let { onclose }: Props = $props();

  let sentence = $state('');
  const list = new CursorList<DuplicateFile>(
    (cursor, signal) =>
      getDuplicateFiles(cursor, signal).then((res) => {
        sentence = res.sentence;
        return { ...res, items: res.files };
      }),
    () => listKey('/library/cleanup/duplicate-files'),
  );
  onMount(() => {
    void list.restore();
    return () => list.dispose();
  });

  const pathOf = (f: DuplicateFile): string => `${f.source_name}/${f.path}`;

  async function copy(): Promise<void> {
    try {
      await navigator.clipboard.writeText(list.items.map(pathOf).join('\n'));
      toastStore.success(
        `${plural(list.items.length, 'path')} copied (${shownOfTotal(list.items.length, list.total, list.totalCapped, list.totalUnknown)})`,
      );
    } catch {
      toastStore.error(
        'The list could not be copied. Allow this page to use the clipboard.',
      );
    }
  }
</script>

<section
  class="flex flex-col gap-3"
  aria-labelledby="dup-files-heading"
  data-testid="duplicate-files"
>
  <div class="flex flex-wrap items-end justify-between gap-2">
    <h2 id="dup-files-heading" class="text-title font-semibold text-fg-1">
      Files that repeat a photo
    </h2>
    <div class="flex flex-wrap gap-2">
      <Button
        icon="copy"
        class="touch:min-h-11"
        disabled={list.items.length === 0}
        data-testid="files-copy"
        onclick={() => void copy()}
      >
        Copy list
      </Button>
      <Button class="touch:min-h-11" data-testid="files-close" onclick={onclose}>
        Close the list
      </Button>
    </div>
  </div>
  {#if list.status === 'loading'}
    <div data-testid="files-loading"><Skeleton lines={5} /></div>
  {:else if list.status === 'failed'}
    <ErrorState
      title="The files did not load"
      error={list.error}
      onretry={() => void list.load()}
    />
  {:else if list.items.length === 0}
    <EmptyState title="No file repeats a photo" description={sentence} />
  {:else}
    <p class="text-meta text-fg-2" data-testid="files-sentence">{sentence}</p>
    <VirtualRows
      items={list.items}
      itemKey={(file) => `${file.source_name}/${file.path}/${file.image_id}`}
      label="Files that repeat a photo"
      total={list.total}
      capped={list.totalCapped}
      unknown={list.totalUnknown}
      busy={list.moreBusy}
      kept={list}
      frame
    >
      {#snippet row(file)}
        <div
          class="flex items-center justify-between gap-3 px-3 py-2"
          data-testid="files-row"
        >
          <span class="min-w-0">
            <span class="block truncate text-body text-fg-1" title={pathOf(file)}>
              {file.path}
            </span>
            <span class="block truncate text-meta text-fg-3">{file.source_name}</span>
          </span>
          <span class="shrink-0 text-meta tabular-nums text-fg-2">
            {formatBytes(file.size_bytes)}
          </span>
        </div>
      {/snippet}
    </VirtualRows>
    {#if list.nextCursor !== null}
      <InfiniteFooter
        shown={list.items.length}
        total={list.total}
        capped={list.totalCapped}
        unknown={list.totalUnknown}
        noun="files"
        loading={list.moreBusy}
        error={list.moreError}
        testid="files-more"
        onmore={() => list.more()}
      />
    {/if}
  {/if}
</section>
