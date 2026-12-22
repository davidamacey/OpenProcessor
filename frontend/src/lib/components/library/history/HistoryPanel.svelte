<script module lang="ts">
  /** The panel's move for the undo key: the caller's newest operation that is not undone. */
  export { undoLast } from '$components/library/history/undoLast';
</script>

<script lang="ts">
  /**
   * The library's History in a side drawer: its operations newest first, each with the sentence
   * the server wrote, the time, the photo count, an Undone badge (or the served word of an act that
   * is not finished, which offers Undo only once no job owns it) and an Undo button on any row
   * (undoing an older step keeps later changes to the same photos, and the served note under the
   * list says so). A row opens to the photos it touched, a page at a time. Everything the person
   * reads is served; the panel holds no wording of its own beyond the controls.
   */
  import { onMount } from 'svelte';
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import Drawer from '$components/ui/Drawer.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    LabelledChoice,
    OperationDetail,
    OperationRow,
  } from '$contracts/ts/libraryWire';
  import CoveredPicture from '$components/privacy/CoveredPicture.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import {
    getLibraryOperation,
    getLibraryOperations,
    undoLibraryOperation,
  } from '$lib/api_library';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    onclose: () => void;
  }
  let { onclose }: Props = $props();

  type Who = 'all' | 'mine';
  let who = $state<Who>('all');
  let note = $state('');
  let kindOptions = $state.raw<LabelledChoice[]>([]);
  let kinds = $state.raw<string[]>([]);
  let undoing = $state<string | null>(null);
  let opened = $state.raw<Record<string, OperationDetail | 'loading' | 'failed'>>({});
  let morePhotos = $state<string | null>(null);

  const list = new CursorList<OperationRow>((cursor, signal) =>
    getLibraryOperations(
      {
        cursor,
        limit: 50,
        mine: who === 'mine',
        ...(kinds.length > 0 ? { kinds } : {}),
      },
      signal,
    ).then((res) => {
      note = res.undo_note;
      kindOptions = res.kind_options;
      return { ...res, items: res.operations };
    }),
  );
  onMount(() => {
    void list.load();
    return () => list.dispose();
  });

  function choose(next: Who): void {
    who = next;
    opened = {};
    void list.load();
  }

  function toggleKind(kind: string): void {
    kinds = kinds.includes(kind) ? kinds.filter((k) => k !== kind) : [...kinds, kind];
    opened = {};
    void list.load();
  }

  async function undo(row: OperationRow): Promise<void> {
    if (undoing) return;
    undoing = row.op_id;
    try {
      const res = await undoLibraryOperation(row.op_id);
      toastStore.success(res.sentence ?? `Undone: ${row.label}`);
      await list.load(true);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      undoing = null;
    }
  }

  async function toggle(row: OperationRow): Promise<void> {
    if (opened[row.op_id]) {
      const { [row.op_id]: _closed, ...rest } = opened;
      opened = rest;
      return;
    }
    opened = { ...opened, [row.op_id]: 'loading' };
    try {
      const detail = await getLibraryOperation(row.op_id, null, 24);
      opened = { ...opened, [row.op_id]: detail };
    } catch {
      opened = { ...opened, [row.op_id]: 'failed' };
    }
  }

  async function morePhotosOf(row: OperationRow): Promise<void> {
    const shown = opened[row.op_id];
    if (!shown || typeof shown === 'string' || shown.next_cursor === null) return;
    morePhotos = row.op_id;
    try {
      const next = await getLibraryOperation(row.op_id, shown.next_cursor, 24);
      opened = {
        ...opened,
        [row.op_id]: { ...next, photos: [...shown.photos, ...next.photos] },
      };
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      morePhotos = null;
    }
  }
</script>

<Drawer label="History" side="right" widthClass="w-[26rem]" {onclose}>
  <div class="flex flex-col gap-3 p-4" data-testid="history-panel">
    <Segmented
      label="Whose changes"
      value={who}
      options={[
        { value: 'all', label: 'Everyone' },
        { value: 'mine', label: 'Mine' },
      ]}
      onchange={(v) => choose(v as Who)}
    />
    {#if kindOptions.length > 0}
      <div class="flex flex-wrap gap-1" role="group" aria-label="Kinds of change">
        {#each kindOptions as option (option.value)}
          <span data-testid="history-kind" role="presentation">
            <Chip
              pressed={kinds.includes(option.value)}
              onclick={() => toggleKind(option.value)}
            >
              {option.label}
            </Chip>
          </span>
        {/each}
      </div>
    {/if}
    {#if list.status === 'loading'}
      <div data-testid="history-loading"><Skeleton lines={5} /></div>
    {:else if list.status === 'failed'}
      <ErrorState
        title="The history did not load"
        error={list.error}
        onretry={() => void list.load()}
      />
    {:else if list.items.length === 0}
      <p class="text-body text-fg-2" data-testid="history-empty">Nothing here yet.</p>
    {:else}
      <ul class="flex flex-col gap-2" data-testid="history-list">
        {#each list.items as row (row.op_id)}
          {@const detail = opened[row.op_id]}
          <li
            class="rounded-card border border-line bg-surface-1 p-3"
            data-testid="history-row"
          >
            <div class="flex items-start justify-between gap-2">
              <div class="min-w-0">
                <p class="text-body text-fg-1" data-testid="history-label">{row.label}</p>
                <p class="text-meta text-fg-2">
                  {formatInstant(row.created_at)} · {plural(row.n_media, 'photo')}
                </p>
              </div>
              {#if row.undone}
                <Badge tone="neutral">Undone</Badge>
              {:else if row.state !== null}
                <span data-testid="history-state">
                  <Badge tone={row.state === 'interrupted' ? 'warn' : 'info'}>
                    {row.state_label}
                  </Badge>
                </span>
              {/if}
            </div>
            <div class="mt-2 flex items-center gap-2">
              <Button
                size="sm"
                variant="secondary"
                icon="undo-2"
                disabled={undoing !== null || row.state === 'writing'}
                data-testid="history-undo"
                onclick={() => void undo(row)}
              >
                Undo
              </Button>
              <Button
                size="sm"
                variant="ghost"
                aria-expanded={detail !== undefined}
                data-testid="history-open"
                onclick={() => void toggle(row)}
              >
                {detail !== undefined ? 'Hide photos' : 'Show photos'}
              </Button>
            </div>
            {#if detail === 'loading'}
              <div class="mt-2"><Skeleton lines={2} /></div>
            {:else if detail === 'failed'}
              <p
                class="mt-2 text-meta text-danger-text"
                data-testid="history-detail-failed"
              >
                The photos did not load.
              </p>
            {:else if detail}
              <ul class="mt-2 flex flex-wrap gap-1" data-testid="history-photos">
                {#each detail.photos as photo (photo.image_id)}
                  <li>
                    <CoveredPicture
                      class="size-14 rounded-chip"
                      src={photo.thumbnail_url}
                      alt={photo.alt}
                      boxes={photo.redact}
                      pending={photo.redact_pending}
                    />
                  </li>
                {/each}
              </ul>
              {#if detail.photos.length === 0}
                <p class="mt-2 text-meta text-fg-2">No photos to show.</p>
              {/if}
              {#if detail.next_cursor !== null}
                <Button
                  size="sm"
                  variant="ghost"
                  disabled={morePhotos === row.op_id}
                  data-testid="history-more-photos"
                  onclick={() => void morePhotosOf(row)}
                >
                  More photos
                </Button>
              {/if}
            {/if}
          </li>
        {/each}
      </ul>
      {#if list.nextCursor !== null}
        <Button
          variant="secondary"
          disabled={list.moreBusy}
          data-testid="history-more"
          onclick={() => void list.more()}
        >
          Older
        </Button>
      {/if}
      {#if list.moreError}
        <p class="text-meta text-danger-text">{apiErrorText(list.moreError)}</p>
      {/if}
      <p class="text-meta text-fg-2" data-testid="history-note">{note}</p>
    {/if}
  </div>
</Drawer>
