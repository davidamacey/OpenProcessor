<script lang="ts">
  /**
   * A memory from a few words: queues the job, shows where it stands and opens the memory it
   * made. Refusals and failures are the server's sentences. Leaving the screen stops following.
   */
  import { onDestroy } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { memoryFromWords } from '$lib/api_libraryMemories';
  import { plural } from '$lib/format/plural';
  import { followJob } from '$lib/jobs/followJob';
  import { libraryHref } from '$lib/library/libraryUrl';
  import type { JobView } from '$lib/types_jobs';

  const LENGTHS = [
    { value: 'short', label: 'Short' },
    { value: 'standard', label: 'Standard' },
    { value: 'long', label: 'Long' },
  ];
  /** The route's own bound on the words. */
  const MAX_WORDS = 500;

  let words = $state('');
  let length = $state('standard');
  let busy = $state(false);
  let status = $state('');
  let failure = $state('');
  const ctrl = new AbortController();
  onDestroy(() => ctrl.abort());

  function seen(job: JobView): void {
    status = job.status === 'queued' ? 'waiting to start' : 'looking for photos';
  }

  async function finish(job: JobView): Promise<void> {
    status = '';
    if (job.status !== 'completed' && job.status !== 'completed_with_errors') {
      failure = job.error_message ?? job.pause_reason ?? 'The memory was not made';
      return;
    }
    const { memory_id: made, skipped, photos } = job.result ?? {};
    if (typeof made === 'string') {
      const path = libraryHref(`/library/memories/${encodeURIComponent(made)}`);
      await goto(resolve(path as '/'));
    } else if (skipped === 'too_few_photos' && typeof photos === 'number') {
      status = `Only ${plural(photos, 'photo')} matched once look-alikes are left out, too few for a memory. Try other words.`;
    } else if (skipped === 'memories_disabled') {
      failure = 'Memories are switched off in the library settings';
    } else {
      failure = 'The memory was not made';
    }
  }

  async function make(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    const prompt = words.trim();
    if (busy || !prompt) return;
    busy = true;
    failure = '';
    status = 'waiting to start';
    try {
      const ref = await memoryFromWords({ prompt, length });
      await finish(await followJob(ref.id, { signal: ctrl.signal, onUpdate: seen }));
    } catch (err) {
      if (ctrl.signal.aborted) return;
      status = '';
      failure = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<form class="mb-4 flex flex-col gap-2" onsubmit={make} data-testid="words-form">
  <label class="text-meta text-fg-2" for="memory-words">
    Type a few words to make a memory
  </label>
  <div class="flex flex-wrap items-center gap-2">
    <input
      id="memory-words"
      class="input min-w-0 grow basis-56 touch:min-h-11"
      type="text"
      maxlength={MAX_WORDS}
      placeholder="Our hikes in autumn"
      bind:value={words}
      data-testid="words-input"
    />
    <Segmented
      label="Length"
      value={length}
      onchange={(v) => (length = v)}
      options={LENGTHS}
    />
    <Button
      type="submit"
      class="touch:min-h-11"
      icon="memories"
      loading={busy}
      disabled={words.trim() === ''}
      data-testid="words-make"
    >
      Make memory
    </Button>
  </div>
  <p class="text-meta text-fg-2" role="status" data-testid="words-status">{status}</p>
  {#if failure}
    <p class="text-meta text-danger-text" role="alert" data-testid="words-failure">
      {failure}
    </p>
  {/if}
</form>
