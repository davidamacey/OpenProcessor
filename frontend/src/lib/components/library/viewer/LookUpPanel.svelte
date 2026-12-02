<script lang="ts">
  /**
   * "What is this?" for the open photo: the panel asks the library's own model about the picture
   * and shows what the server answers. A press starts a job; the panel reads it every second
   * until it ends. The answer, the model's name and the caveat ("... may be wrong and is not
   * saved") are the server's words, shown as served; the panel never saves the answer and offers
   * no way to.
   */
  import { onMount } from 'svelte';
  import type { LookUpAnswer } from '$contracts/ts/libraryWire';
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import Drawer from '$components/ui/Drawer.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { getLookUp, startLookUp } from '$lib/api_libraryLookup';
  import { LOOKUP_WORDS } from '$lib/library/pendingWords';

  interface Props {
    imageId: string;
    onclose: () => void;
  }
  let { imageId, onclose }: Props = $props();

  /** How often the running look-up is read. */
  const POLL_MS = 1000;
  /** The server ends a look-up within 150 s (its hard limit): reading stops a little after. */
  const POLL_MAX = 180;

  let result = $state.raw<LookUpAnswer | null>(null);
  /** Why the panel is not showing a look-up: the title says whether it never started or did not end. */
  let refusal = $state.raw<{ title: string; message: string } | null>(null);
  let ctrl: AbortController | null = null;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const running = $derived(
    refusal === null && (result === null || result.state === 'running'),
  );

  function stop(): void {
    clearTimeout(timer);
    ctrl?.abort();
    ctrl = null;
  }

  /** Resolves after `ms`, or at once when `signal` aborts, so a closed panel leaves no timer behind. */
  const pause = (ms: number, signal: AbortSignal): Promise<void> =>
    new Promise((resolve) => {
      const done = (): void => {
        clearTimeout(timer);
        signal.removeEventListener('abort', done);
        resolve();
      };
      timer = setTimeout(done, ms);
      signal.addEventListener('abort', done);
    });

  async function ask(): Promise<void> {
    stop();
    result = null;
    refusal = null;
    const mine = (ctrl = new AbortController());
    let job;
    try {
      job = await startLookUp(imageId);
    } catch (e) {
      if (!mine.signal.aborted) {
        refusal = { title: LOOKUP_WORDS.notStarted, message: apiErrorText(e) };
      }
      return;
    }
    try {
      for (let n = 0; n < POLL_MAX; n++) {
        if (mine.signal.aborted) return;
        const read = await getLookUp(imageId, job.id, mine.signal);
        if (mine.signal.aborted) return;
        result = read;
        if (read.state !== 'running') return;
        await pause(POLL_MS, mine.signal);
      }
      refusal = { title: LOOKUP_WORDS.notFinished, message: LOOKUP_WORDS.tooLong };
    } catch (e) {
      if (!mine.signal.aborted) {
        refusal = { title: LOOKUP_WORDS.notFinished, message: apiErrorText(e) };
      }
    }
  }

  onMount(() => {
    void ask();
    return stop;
  });
</script>

<Drawer label="What is this?" side="right" widthClass="w-96" {onclose}>
  <div class="flex flex-col gap-3 p-4" data-testid="lookup-panel">
    {#if refusal !== null}
      <ErrorState
        title={refusal.title}
        message={refusal.message}
        onretry={() => void ask()}
      />
    {:else if running}
      <div data-testid="lookup-busy" aria-live="polite">
        <p class="mb-2 text-body text-fg-2">{LOOKUP_WORDS.busy}</p>
        <Skeleton lines={3} />
      </div>
    {:else if result}
      {#if result.state === 'done' && result.answer}
        <section class="flex flex-col gap-2" aria-labelledby="lookup-answer-heading">
          <div class="flex items-center justify-between gap-2">
            <h2 id="lookup-answer-heading" class="text-title font-semibold text-fg-1">
              Answer
            </h2>
            {#if result.model_label}
              <span data-testid="lookup-model"><Badge>{result.model_label}</Badge></span>
            {/if}
          </div>
          <p class="text-body whitespace-pre-line text-fg-1" data-testid="lookup-answer">
            {result.answer}
          </p>
        </section>
      {/if}
      <p
        class="text-meta {result.state === 'done' ? 'text-fg-3' : 'text-fg-1'}"
        data-testid="lookup-caveat"
        role={result.state === 'failed' ? 'alert' : undefined}
      >
        {result.caveat}
      </p>
    {/if}
    {#if !running && refusal === null && result?.state !== 'unavailable'}
      <div>
        <Button
          variant="secondary"
          icon="refresh-cw"
          class="touch:min-h-11"
          data-testid="lookup-again"
          onclick={() => void ask()}
        >
          {LOOKUP_WORDS.again}
        </Button>
      </div>
    {/if}
  </div>
</Drawer>
