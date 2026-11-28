<script lang="ts">
  /**
   * A stored config doc's served revision history (§4.2, §7.2), newest as
   * served; "View" opens one read-only in the editor.
   */
  import type { ConfigEditorView } from '$lib/config/configEditor.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import { formatInstant } from '$lib/format/date';

  interface Props {
    ed: ConfigEditorView;
  }

  let { ed }: Props = $props();
</script>

{#if ed.revisions}
  <section class="surface flex flex-col gap-2 p-4 text-body" aria-label="Revisions">
    <h2 class="text-body font-semibold">Revisions</h2>
    {#if ed.revisionError}<p class="text-meta text-danger-text">
        {ed.revisionError}
      </p>{/if}
    {#if ed.revisions.length === 0}
      <div data-testid="revisions-empty">
        <EmptyState
          title="No revisions yet"
          description="Each time you save a change, the saved version is listed here."
        />
      </div>
    {/if}
    <ul class="space-y-1" data-testid="revisions">
      {#each ed.revisions as r (r.revision)}
        <li
          class="flex flex-wrap items-center gap-2 text-meta"
          data-testid="revision-row"
          data-revision={r.revision}
        >
          <span class="tabular-nums">r{r.revision}</span>
          <span class="text-fg-3" title={r.saved_at}>{formatInstant(r.saved_at)}</span>
          {#if r.revision === ed.doc?.revision}<span class="text-fg-2">latest</span>{/if}
          {#if ed.doc?.active && r.revision === ed.doc.active_revision}<span
              class="text-success-text"
            >
              active
            </span>{/if}
          <span class="grow"></span>
          <button
            type="button"
            class="btn btn-sm"
            disabled={ed.viewing?.revision === r.revision}
            onclick={() => void ed.viewRevision(r.revision)}
          >
            View
          </button>
          {#if r.description}
            <span class="w-full text-fg-2">{r.description}</span>
          {/if}
          {#if r.cloned_from}
            <span class="w-full text-fg-3">cloned from <code>{r.cloned_from}</code></span>
          {/if}
        </li>
      {/each}
    </ul>
  </section>
{/if}
