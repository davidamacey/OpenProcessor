<script lang="ts">
  /**
   * The sharing and class-mapping part of one `/models` card (projects P2,
   * §5.5), all from served fields:
   *
   * - another project's shared model: a project chip (the served project
   *   list's display name for that slug, else the slug) and "shared";
   * - the active project's own promoted model (served `owned`): its served
   *   sharing state and, when the served sharing revision is present, the
   *   owner-only toggle (`onshare` opens the confirm dialog);
   * - the served `class_mapping`: "N classes map", the served unmapped
   *   names, and a lazily loaded name-by-name mapping. Class ids never
   *   cross projects, so none is rendered.
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import {
    canToggleSharing,
    mappingText,
    sharingRole,
    unmappedText,
  } from '$lib/modelSharing';
  import type { ModelSharing } from '$lib/models/modelSharingController.svelte';
  import type { ModelInfo } from '$lib/types_models';

  interface Props {
    model: ModelInfo;
    /** Display name for a served project slug, when the list carries it. */
    projectName: (slug: string) => string;
    sharing: ModelSharing;
    onshare: (m: ModelInfo) => void;
  }
  let { model, projectName, sharing, onshare }: Props = $props();

  const role = $derived(sharingRole(model));
  const mappingState = $derived(sharing.mapping(model.name));
</script>

{#if role !== 'none' || model.class_mapping}
  <div
    class="mt-3 space-y-2 border-t border-line pt-3 text-meta"
    data-testid="model-sharing-{model.name}"
  >
    {#if role === 'foreign' && model.project}
      <div class="flex flex-wrap items-center gap-1.5">
        <span
          class="rounded border border-info-line bg-info-soft px-1.5 py-0.5 text-info-text"
          title="Promoted in project {model.project}"
          data-testid="model-project-chip"
        >
          from {projectName(model.project)}
        </span>
        <span
          class="rounded border border-line-strong bg-surface-0 px-1.5 py-0.5 text-caption text-fg-2"
        >
          shared
        </span>
      </div>
    {:else if role === 'owner'}
      <div class="flex flex-wrap items-center justify-between gap-2">
        <span class="text-fg-2" data-testid="model-sharing-state">
          {model.shared ? 'Shared with other projects' : 'Not shared'}
        </span>
        {#if canToggleSharing(model)}
          <button
            type="button"
            class="btn btn-sm"
            data-testid="model-share-toggle-{model.name}"
            disabled={sharing.pending === model.name}
            onclick={() => onshare(model)}
          >
            {model.shared ? 'Stop sharing' : 'Share with other projects'}
          </button>
        {/if}
      </div>
    {/if}

    {#if model.class_mapping}
      <div data-testid="model-class-mapping">
        <span class="text-fg-2" data-testid="model-mapped-count">
          {mappingText(model.class_mapping)}
        </span>
        {#if model.class_mapping.unmapped.length}
          {@const unmappedLine = unmappedText(model.class_mapping)}
          <Disclosure
            data-testid="model-unmapped"
            class="mt-1"
            summaryClass="text-warn-text"
          >
            {#snippet summary()}{unmappedLine}{/snippet}
            <p class="mt-1 break-words text-fg-2" data-testid="model-unmapped-names">
              {model.class_mapping.unmapped.join(', ')}
            </p>
          </Disclosure>
        {/if}
        <Disclosure
          data-testid="model-mapping-details"
          ontoggle={(e) => {
            if ((e.currentTarget as HTMLDetailsElement).open)
              void sharing.loadMapping(model.name);
          }}
          class="mt-1"
          summaryClass="text-fg-2 hover:text-fg-1"
        >
          {#snippet summary()}Class mapping{/snippet}
          {#if mappingState?.status === 'loading'}
            <p class="mt-1 text-fg-3">Loading…</p>
          {:else if mappingState?.status === 'error'}
            <p class="mt-1 text-danger-text" data-testid="model-mapping-error">
              {mappingState.message}
            </p>
          {:else if mappingState?.status === 'ok'}
            {@const m = mappingState.mapping}
            <table class="mt-1 w-full" data-testid="model-mapping-table">
              <thead class="text-left text-meta text-fg-2 font-medium">
                <tr>
                  <th class="py-0.5 pr-2 font-normal">Model class</th>
                  <th class="py-0.5 pr-2 font-normal">This project</th>
                  <th class="py-0.5 font-normal">Match</th>
                </tr>
              </thead>
              <tbody>
                {#each m.entries as e (e.model_id)}
                  <tr class="border-t border-line/60">
                    <td class="py-0.5 pr-2 text-fg-1">{e.model_name}</td>
                    <td class="py-0.5 pr-2 {e.class_name ? 'text-fg-1' : 'text-fg-3'}">
                      {e.class_name ?? '—'}
                    </td>
                    <td class="py-0.5 text-fg-2">
                      {m.labels?.match?.[e.match] ?? e.match}
                    </td>
                  </tr>
                {/each}
              </tbody>
            </table>
            {#if m.not_covered.length}
              <p class="mt-1 text-fg-3" data-testid="model-not-covered">
                Not predicted by this model: {m.not_covered.join(', ')}
              </p>
            {/if}
          {/if}
        </Disclosure>
      </div>
    {/if}
  </div>
{/if}
