<script lang="ts">
  /**
   * The models the server serves, with the class names of the ones uploaded here and Load, Unload
   * and Delete for each. The status, every message and every refusal are the server's words; the
   * list decides nothing (a model the server will not delete answers with its own sentence).
   */
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import type { ModelListEntry } from '$lib/types_models';

  interface Props {
    models: ModelListEntry[];
    /** Class names by model name, from the finished uploads. */
    classNames: Record<string, string[]>;
    /** The model an action is running for. */
    busy: string | null;
    onload: (name: string) => void;
    onunload: (name: string) => void;
    ondelete: (name: string) => void;
  }
  let { models, classNames, busy, onload, onunload, ondelete }: Props = $props();

  const READY = 'READY';
</script>

{#if models.length === 0}
  <EmptyState
    title="No models yet"
    description="A model you add appears here."
    icon="scan"
  />
{:else}
  <ul class="flex flex-col gap-2" data-testid="model-list">
    {#each models as m (m.name)}
      {@const names = classNames[m.name] ?? []}
      <li
        class="flex flex-col gap-2 rounded-card border border-line p-3 sm:flex-row sm:items-start sm:justify-between"
        data-testid="model-row-{m.name}"
      >
        <div class="min-w-0">
          <p class="truncate text-body font-medium text-fg-1">{m.name}</p>
          <p class="text-meta text-fg-2">{m.status}</p>
          {#if names.length > 0}
            <ul class="mt-1 flex flex-wrap gap-1" aria-label="Classes of {m.name}">
              {#each names as c (c)}
                <li class="rounded-full border border-line px-2 text-caption text-fg-2">
                  {c}
                </li>
              {/each}
            </ul>
          {/if}
        </div>
        <div class="flex shrink-0 gap-2">
          {#if m.status === READY}
            <Button
              size="sm"
              loading={busy === m.name}
              disabled={busy !== null}
              onclick={() => onunload(m.name)}
              data-testid="model-unload-{m.name}"
            >
              Unload
            </Button>
          {:else}
            <Button
              size="sm"
              loading={busy === m.name}
              disabled={busy !== null}
              onclick={() => onload(m.name)}
              data-testid="model-load-{m.name}"
            >
              Load
            </Button>
          {/if}
          <Button
            size="sm"
            variant="danger"
            icon="trash"
            disabled={busy !== null}
            onclick={() => ondelete(m.name)}
            data-testid="model-delete-{m.name}"
          >
            Delete
          </Button>
        </div>
      </li>
    {/each}
  </ul>
{/if}
