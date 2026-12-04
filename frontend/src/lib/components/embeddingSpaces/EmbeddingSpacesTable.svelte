<script lang="ts">
  /**
   * The spaces of one target as served: encoder, size, role, status, when it became ready, the
   * documents holding a vector, the run followed in this tab, and the writes a row offers. A
   * primary space offers neither promote nor retire; every other refusal is the server's.
   */
  import CopyId from '$components/ui/CopyId.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import ReindexRunProgress from '$components/embeddingSpaces/ReindexRunProgress.svelte';
  import { formatDay, formatInstant } from '$lib/format/date';
  import type {
    EmbeddingSpacesState,
    SpaceAction,
  } from '$lib/embeddingSpaces/embeddingSpacesController.svelte';
  import type { EmbeddingSpaceView } from '$lib/types_embeddingSpaces';

  interface Props {
    state: EmbeddingSpacesState;
    target: string;
    /** The served `target_label`: the heading of the table. */
    targetLabel: string;
    spaces: EmbeddingSpaceView[];
    onaction: (action: SpaceAction, space: EmbeddingSpaceView) => void;
    onevaluation: (space: EmbeddingSpaceView) => void;
  }

  let {
    state: st,
    target,
    targetLabel,
    spaces,
    onaction,
    onevaluation,
  }: Props = $props();

  // The same minimum widths in every target's table, so the columns of the item, box and frame
  // tables start at the same place.
  const columns: Column<EmbeddingSpaceView>[] = [
    { id: 'space', label: 'Space', value: (s) => s.display_name },
    { id: 'encoder', label: 'Encoder', value: (s) => s.encoder_name },
    { id: 'size', label: 'Size', numeric: true, value: (s) => s.dim },
    { id: 'role', label: 'Role', value: (s) => s.role_label },
    { id: 'status', label: 'Status', value: (s) => s.status_label },
    { id: 'ready', label: 'Ready', value: (s) => s.ready_at ?? '' },
    {
      id: 'docs',
      label: 'Vectors',
      title: 'Documents holding a vector in this space',
      numeric: true,
      value: (s) => s.docs_with_vector ?? -1,
    },
    { id: 'build', label: 'Build' },
    { id: 'actions', label: 'Actions', acts: true },
  ];
  const WIDTH: Record<string, string> = {
    space: 'min-w-48',
    encoder: 'min-w-48',
    size: 'block whitespace-normal',
    role: 'min-w-20 whitespace-nowrap',
    status: 'min-w-24 whitespace-nowrap',
    ready: 'min-w-36 whitespace-nowrap',
    docs: 'block min-w-24 whitespace-nowrap',
    build: 'min-w-48',
  };
</script>

<section
  class="surface min-w-0 p-4"
  aria-label="{targetLabel} spaces"
  data-testid="space-table"
  data-target={target}
>
  <h2 class="mb-2 text-title font-semibold">{targetLabel} spaces</h2>
  <DataTable
    {columns}
    rows={spaces}
    rowKey={(s) => s.space_key}
    label="{targetLabel} spaces"
    maxHeightClass="max-h-none"
    stackUntil="7xl"
  >
    {#snippet cell(s, col)}
      {@const run = st.runOf(s)}
      {#if col.id === 'space'}
        <span
          class="inline-flex items-center gap-1 text-meta {WIDTH.space}"
          data-testid="space-row"
          data-space={s.space_key}
        >
          {s.display_name}<CopyId what="Space id" value={s.space_key} />
        </span>
      {:else if col.id === 'encoder'}
        <span class="inline-flex items-center gap-1 text-meta {WIDTH.encoder}">
          {s.encoder_name}
          <CopyId what="Encoder id" value="{s.model_key} v{s.model_version}" />
        </span>
      {:else if col.id === 'size'}
        <span class="text-meta {WIDTH.size}">{s.dim_label}</span>
      {:else if col.id === 'role'}
        <span class="block text-meta {WIDTH.role}" data-testid="space-role">
          {s.role_label}
        </span>
      {:else if col.id === 'status'}
        <span class="text-meta {WIDTH.status}" data-testid="space-status">
          {s.status_label}
        </span>
      {:else if col.id === 'ready'}
        <span
          class="text-meta text-fg-2 {WIDTH.ready}"
          title={s.ready_at ? formatInstant(s.ready_at) : undefined}
        >
          {s.ready_at ? formatDay(s.ready_at) : (s.ready_at_note ?? '')}
        </span>
      {:else if col.id === 'docs'}
        <span class="text-meta {WIDTH.docs}">
          {s.docs_with_vector_label}
        </span>
      {:else if col.id === 'build'}
        <span class="block {WIDTH.build}">
          {#if run}
            <ReindexRunProgress {run} />
          {:else if s.run_status}
            <span
              class="flex flex-wrap items-center gap-2 text-meta"
              data-testid="last-run"
            >
              <span
                class="rounded border border-line-strong px-1.5 text-caption text-fg-1"
                data-testid="last-run-status"
              >
                {s.run_status_label ?? s.run_status}
              </span>
              <span class="text-fg-2">{s.run_mode_label ?? s.run_mode}</span>
            </span>
          {:else if s.build_note}
            <span class="block text-meta text-fg-3" data-testid="build-note">
              {s.build_note}
            </span>
          {/if}
        </span>
      {:else if col.id === 'actions'}
        <div class="flex min-w-28 flex-wrap justify-end gap-1">
          <button
            type="button"
            class="btn btn-sm"
            aria-label="Restart or backfill {s.display_name}"
            onclick={() => onaction('build', s)}
          >
            Restart or backfill
          </button>
          {#if st.isFollowing(s)}
            <button
              type="button"
              class="btn btn-sm"
              aria-label="Cancel build of {s.display_name}"
              onclick={() => onaction('cancel', s)}
            >
              Cancel build
            </button>
          {/if}
          {#if s.role !== 'primary'}
            <button
              type="button"
              class="btn btn-sm"
              data-testid="space-evaluation-open"
              aria-label="Evaluation, {s.display_name}"
              onclick={() => onevaluation(s)}
            >
              Evaluation
            </button>
            <button
              type="button"
              class="btn btn-sm"
              aria-label="Promote {s.display_name}"
              onclick={() => onaction('promote', s)}
            >
              Promote
            </button>
            <button
              type="button"
              class="btn btn-sm"
              aria-label="Retire {s.display_name}"
              onclick={() => onaction('retire', s)}
            >
              Retire
            </button>
          {/if}
        </div>
      {/if}
    {/snippet}
  </DataTable>
</section>
