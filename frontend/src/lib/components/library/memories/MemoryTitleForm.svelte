<script lang="ts">
  /**
   * The memory's title and subtitle, written against the revision on screen. The server refuses
   * a stale revision with its own sentence, which is shown as sent.
   */
  import Button from '$components/ui/Button.svelte';
  import type { Memory } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { patchMemory } from '$lib/api_libraryMemories';

  interface Props {
    memory: Memory;
    onsaved: (memory: Memory) => void;
  }
  let { memory, onsaved }: Props = $props();

  // svelte-ignore state_referenced_locally
  let title = $state(memory.title);
  // svelte-ignore state_referenced_locally
  let subtitle = $state(memory.subtitle ?? '');
  let busy = $state(false);
  let error = $state<string | null>(null);

  const changed = $derived(
    title.trim() !== memory.title || (subtitle.trim() || null) !== memory.subtitle,
  );

  async function save(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (busy || !changed || title.trim() === '') return;
    busy = true;
    error = null;
    try {
      const saved = await patchMemory(memory.memory_id, {
        title: title.trim(),
        subtitle: subtitle.trim() === '' ? null : subtitle.trim(),
        state: null,
        note: null,
        expected_revision: memory.revision,
      });
      title = saved.title;
      subtitle = saved.subtitle ?? '';
      onsaved(saved);
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<form onsubmit={save} class="flex flex-col gap-3" data-testid="title-form">
  <label class="block text-body">
    <span class="mb-1 block text-meta text-fg-2">Title</span>
    <input
      class="input w-full"
      type="text"
      bind:value={title}
      maxlength="200"
      required
      data-testid="memory-title"
    />
  </label>
  <label class="block text-body">
    <span class="mb-1 block text-meta text-fg-2">Subtitle</span>
    <input
      class="input w-full"
      type="text"
      bind:value={subtitle}
      maxlength="200"
      data-testid="memory-subtitle"
    />
    <span class="mt-1 block text-caption text-fg-3">
      Optional. Shown under the title.
    </span>
  </label>
  {#if error}
    <p class="text-body text-danger-text" role="alert" data-testid="title-error">
      {error}
    </p>
  {/if}
  <div>
    <Button
      class="touch:min-h-11"
      type="submit"
      loading={busy}
      disabled={!changed || title.trim() === ''}
      disabledReason={title.trim() === ''
        ? 'Give the memory a title first.'
        : 'Change the title or the subtitle first.'}
      data-testid="title-save"
    >
      Save title
    </Button>
  </div>
</form>
