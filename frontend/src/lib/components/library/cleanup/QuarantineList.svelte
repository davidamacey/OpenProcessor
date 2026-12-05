<script lang="ts">
  /**
   * The originals moved aside when the trash was emptied: where each one was, its size, its
   * served state ("ready for you to delete" once the days have passed; the product never deletes
   * it) and a Restore that puts it back and brings the photo back in. The served sentence and any
   * served refusals of a move sit above the list. The section is absent while the library has no
   * quarantine and holds nothing.
   */
  import { onMount } from 'svelte';
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import VirtualRows from '$components/ui/VirtualRows.svelte';
  import type { Quarantine, QuarantineItem } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { undoLibraryOperation } from '$lib/api_library';
  import { getQuarantine, postQuarantineRestore } from '$lib/api_libraryTidy';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import { formatBytes } from '$lib/format/bytes';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { listKey } from '$lib/listCache';
  import { toastStore } from '$stores/toast.svelte';

  const UNDO_TTL_MS = 8000;
  let head = $state.raw<Pick<
    Quarantine,
    'enabled' | 'days' | 'refusals' | 'sentence'
  > | null>(null);
  let restoring = $state<string | null>(null);

  const list = new CursorList<QuarantineItem>(
    (cursor, signal) =>
      getQuarantine(cursor, signal).then((res) => {
        head = res;
        return { ...res, items: res.items };
      }),
    () => listKey('/library/cleanup/quarantine'),
  );
  onMount(() => {
    void list.restore();
    return () => list.dispose();
  });

  const shown = $derived(
    list.status !== 'ready' || head?.enabled || list.items.length > 0,
  );

  async function restore(item: QuarantineItem): Promise<void> {
    if (restoring) return;
    restoring = item.item_id;
    try {
      const res = await postQuarantineRestore({ item_ids: [item.item_id] });
      toastStore.push({
        kind: 'success',
        text: `${plural(res.n_photos, 'file')} restored`,
        ttl_ms: UNDO_TTL_MS,
        ...(res.op_id
          ? { action: { label: 'Undo', run: () => void undo(res.op_id as string) } }
          : {}),
      });
      await list.load(true);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      restoring = null;
    }
  }

  async function undo(opId: string): Promise<void> {
    try {
      await undoLibraryOperation(opId);
      toastStore.success('Restore undone');
      await list.load(true);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
  }
</script>

{#if shown}
  <section
    class="flex flex-col gap-3"
    aria-labelledby="quarantine-heading"
    data-testid="quarantine-section"
  >
    <h2 id="quarantine-heading" class="text-title font-semibold text-fg-1">
      Moved aside
    </h2>
    {#if list.status === 'loading'}
      <div data-testid="quarantine-loading"><Skeleton lines={4} /></div>
    {:else if list.status === 'failed'}
      <ErrorState
        title="The moved files did not load"
        error={list.error}
        onretry={() => void list.load()}
      />
    {:else}
      {#if head}
        <p class="text-meta text-fg-2" data-testid="quarantine-sentence">
          {head.sentence}
        </p>
        {#if head.refusals.length > 0}
          <ul
            class="rounded-card border border-warn-line bg-warn-soft p-3 text-body text-warn-text"
            data-testid="quarantine-refusals"
          >
            {#each head.refusals as sentence (sentence)}
              <li>{sentence}</li>
            {/each}
          </ul>
        {/if}
      {/if}
      {#if list.items.length === 0}
        <p class="text-body text-fg-2" data-testid="quarantine-empty">
          Nothing has been moved aside.
        </p>
      {:else}
        <VirtualRows
          items={list.items}
          itemKey={(item) => item.item_id}
          label="Files moved aside"
          total={list.total}
          capped={list.totalCapped}
          unknown={list.totalUnknown}
          busy={list.moreBusy}
          kept={list}
          frame
        >
          {#snippet row(item)}
            <div
              class="flex flex-wrap items-center justify-between gap-3 px-3 py-2"
              data-testid="quarantine-row"
            >
              <span class="min-w-0 grow basis-60">
                <span
                  class="block truncate text-body text-fg-1"
                  title={`${item.source_name}/${item.path}`}
                >
                  {item.path}
                </span>
                <span class="block truncate text-meta text-fg-3">
                  {item.source_name}, moved {formatInstant(item.quarantined_at)}
                </span>
              </span>
              <span class="text-meta tabular-nums text-fg-2">
                {formatBytes(item.size_bytes)}
              </span>
              <span data-testid="quarantine-state">
                <Badge tone={item.ready_to_delete ? 'warn' : 'neutral'}>
                  {item.state_label}
                </Badge>
              </span>
              <Button
                icon="rotate-ccw"
                class="touch:min-h-11"
                loading={restoring === item.item_id}
                disabled={restoring !== null}
                data-testid="quarantine-restore"
                onclick={() => void restore(item)}
              >
                Restore
              </Button>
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
            testid="quarantine-more"
            onmore={() => list.more()}
          />
        {/if}
      {/if}
    {/if}
  </section>
{/if}
