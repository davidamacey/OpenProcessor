<script lang="ts">
  /**
   * What the people screens show while face recognition is off: the server's own sentence for
   * why, and what a person can do about it. Whether the library can turn it on, and whether the
   * faces found earlier can be removed, come from the served `faces_enabled` and
   * `faces_available` of the library settings; when those cannot be read, only the sentence is
   * shown (nothing destructive is offered unread).
   */
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import type { LibrarySettings } from '$contracts/ts/libraryWire';
  import { getLibrarySettings } from '$lib/api_librarySettings';
  import PurgeFacesDialog from '$lib/components/library/people/PurgeFacesDialog.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';

  interface Props {
    /** The served reason (the `faces_off` refusal's sentence). */
    message: string;
    /** The faces were removed: the screen reads its lists again. */
    onpurged?: () => void;
  }
  let { message, onpurged = () => {} }: Props = $props();

  let settings = $state<LibrarySettings | null>(null);
  let phase = $state<'loading' | 'ready' | 'unread'>('loading');
  let purging = $state(false);

  $effect(() => {
    const ctrl = new AbortController();
    getLibrarySettings(ctrl.signal).then(
      (res) => {
        settings = res;
        phase = 'ready';
      },
      () => {
        if (!ctrl.signal.aborted) phase = 'unread';
      },
    );
    return () => ctrl.abort();
  });

  // The library can turn it on only while the server has it available.
  const canTurnOn = $derived(
    !!settings && !settings.faces_enabled && settings.faces_available,
  );
</script>

<div data-testid="faces-off">
  <EmptyState icon="faces" title="Face recognition is off" description={message}>
    {#snippet action()}
      {#if phase === 'ready'}
        <div class="flex flex-wrap justify-center gap-2" data-testid="faces-off-acts">
          {#if canTurnOn}
            <a
              class="btn btn-primary touch:min-h-11"
              href={resolve(libraryHref('/library/settings') as '/')}
              data-testid="faces-off-settings"
            >
              Turn it on in the settings
            </a>
          {/if}
          <Button
            icon="trash"
            class="touch:min-h-11"
            data-testid="faces-off-purge"
            onclick={() => (purging = true)}
          >
            Remove faces found so far
          </Button>
        </div>
      {:else if phase === 'unread'}
        <p class="text-meta text-fg-3" data-testid="faces-off-unread">
          The settings could not be read, so no other step is offered here.
        </p>
      {/if}
    {/snippet}
  </EmptyState>
</div>

{#if purging}
  <PurgeFacesDialog onclose={() => (purging = false)} {onpurged} />
{/if}
