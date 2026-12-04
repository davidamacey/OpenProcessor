<script lang="ts">
  /**
   * A title the person's phone suggested for the memory. Use applies it as the person's own title
   * edit and offers Undo; Dismiss puts it away. A refusal (the memory changed since the phone read
   * it, or since this page did) shows the server's sentence as sent. Nothing is drawn unless a
   * draft is offered.
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { Memory } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    dismissTitleDraft,
    patchMemory,
    useTitleDraft,
  } from '$lib/api_libraryMemories';
  import { toastStore } from '$stores/toast.svelte';

  const UNDO_TTL_MS = 8000;
  interface Props {
    memory: Memory;
    /** The memory as the server answered after an act. */
    onmemory: (memory: Memory) => void;
  }
  let { memory, onmemory }: Props = $props();

  const draft = $derived(
    memory.title_draft?.state === 'offered' ? memory.title_draft : null,
  );
  let busy = $state<'use' | 'dismiss' | null>(null);
  let error = $state<string | null>(null);

  async function run(act: 'use' | 'dismiss'): Promise<void> {
    if (busy) return;
    busy = act;
    error = null;
    const before = memory;
    try {
      const done =
        act === 'use'
          ? await useTitleDraft(before.memory_id)
          : await dismissTitleDraft(before.memory_id);
      onmemory(done);
      if (act === 'use') {
        toastStore.push({
          kind: 'success',
          text: `Title changed to "${done.title}"`,
          ttl_ms: UNDO_TTL_MS,
          action: { label: 'Undo', run: () => void undo(before.title, done) },
        });
      }
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = null;
    }
  }

  async function undo(previous: string, from: Memory): Promise<void> {
    try {
      onmemory(
        await patchMemory(from.memory_id, {
          title: previous,
          subtitle: null,
          state: null,
          note: null,
          expected_revision: from.revision,
        }),
      );
      toastStore.success('Undone');
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
  }
</script>

{#if draft}
  <section
    class="rounded-md border border-line bg-surface-2 px-4 py-3"
    aria-labelledby="title-suggestion-heading"
    data-testid="title-suggestion"
  >
    <h2
      id="title-suggestion-heading"
      class="flex items-center gap-1.5 text-body font-semibold text-fg-1"
    >
      <Icon name="smartphone" size={14} class="text-fg-3" />Title suggested by your phone
    </h2>
    <p class="mt-1 text-body text-fg-1" data-testid="title-suggestion-text">
      {draft.text}
    </p>
    {#if draft.device}
      <p class="text-meta text-fg-3">From {draft.device}</p>
    {/if}
    {#if error}
      <p
        class="mt-2 text-body text-danger-text"
        role="alert"
        data-testid="title-suggestion-error"
      >
        {error}
      </p>
    {/if}
    <div class="mt-2 flex flex-wrap gap-2">
      <Button
        class="touch:min-h-11"
        size="sm"
        icon="check"
        loading={busy === 'use'}
        disabled={busy !== null}
        title="Make this the memory's title. You can undo it."
        onclick={() => void run('use')}
        data-testid="title-suggestion-use"
      >
        Use this title
      </Button>
      <Button
        class="touch:min-h-11"
        size="sm"
        variant="ghost"
        icon="x"
        loading={busy === 'dismiss'}
        disabled={busy !== null}
        title="Put the suggestion away and keep the current title."
        onclick={() => void run('dismiss')}
        data-testid="title-suggestion-dismiss"
      >
        Dismiss suggestion
      </Button>
    </div>
  </section>
{/if}
