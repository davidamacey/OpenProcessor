<script lang="ts">
  /**
   * Makes a video of the memory: choose the shape, start the render, follow it by its served
   * status and play the finished file in the app's player. A render the server calls stale (a
   * photo is no longer eligible) is shown as unavailable and offers a new one. The dialog opens on
   * the newest video the server holds for the memory, whichever device made it; a failed one says
   * why, in the job's words.
   */
  import { onDestroy, onMount, untrack } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import VideoPlayer from '$components/ui/VideoPlayer.svelte';
  import type { Render } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { apiErrorText } from '$lib/api_errors';
  import { getJob } from '$lib/api_jobs';
  import { getRender, listMemoryRenders, startRender } from '$lib/api_libraryMemories';
  import { formatBytes } from '$lib/format/bytes';
  import { formatDuration } from '$lib/format/duration';
  import { pollWhile } from '$lib/jobs/followJob';
  import {
    PRESETS,
    RENDER_ACTIVE,
    RENDER_STATUS_WORDS,
    presetFacts,
  } from './memoryWords';

  interface Props {
    memoryId: string;
    title: string;
    /** The preset the timeline is in: the shape offered first. */
    preset: string;
    onclose: () => void;
  }
  let { memoryId, title, preset, onclose }: Props = $props();

  interface Made {
    render_id: string;
    job_id: string | null;
  }

  let chosen = $state(
    untrack(() => (presetFacts(preset) ? preset : Object.keys(PRESETS)[0]!)),
  );
  let render = $state<Render | null>(null);
  let looking = $state(true);
  let starting = $state(false);
  let error = $state<unknown>(null);
  let lookError = $state<unknown>(null);
  let reason = $state<string | null>(null);
  let ctrl = new AbortController();
  const name = $props.id();

  const following = $derived(
    starting ||
      (render !== null && (RENDER_ACTIVE as readonly string[]).includes(render.status)),
  );
  const facts = $derived(presetFacts(chosen));
  const finished = $derived(render?.status === 'done' && !!render.file_url);
  const heading = $derived(finished ? 'Your video' : 'Make a video');

  /** Aborts what was being followed and hands out the signal of the next. */
  function restart(): AbortController {
    ctrl.abort();
    error = null;
    lookError = null;
    reason = null;
    render = null;
    return (ctrl = new AbortController());
  }

  async function follow(made: Made, mine: AbortController): Promise<void> {
    starting = true;
    try {
      render = await pollWhile(
        (signal) => getRender(made.render_id, signal),
        (r) => (RENDER_ACTIVE as readonly string[]).includes(r.status),
        { signal: mine.signal, onUpdate: (r) => (render = r) },
      );
      if (render.status === 'failed' && made.job_id) {
        const job = await getJob(made.job_id, mine.signal);
        reason = job.error_message;
      }
    } catch (e) {
      if (!mine.signal.aborted) error = e;
    } finally {
      if (!mine.signal.aborted) starting = false;
    }
  }

  async function make(): Promise<void> {
    const mine = restart();
    starting = true;
    try {
      const made = await startRender(memoryId, {
        preset: chosen as keyof typeof PRESETS,
        length: null,
      });
      if (!mine.signal.aborted) await follow(made, mine);
    } catch (e) {
      if (mine.signal.aborted) return;
      error = e;
      starting = false;
    }
  }

  /** Opens on the newest video that is finished or on its way, else on what became of the last. */
  async function findMade(): Promise<void> {
    const mine = ctrl;
    try {
      const { renders } = await listMemoryRenders(memoryId, mine.signal);
      if (mine.signal.aborted) return;
      const last =
        renders.find((r) => r.status !== 'failed' && r.status !== 'stale') ?? renders[0];
      if (last) {
        chosen = last.preset;
        await follow(last, mine);
      }
    } catch (e) {
      if (!mine.signal.aborted) lookError = e;
    } finally {
      looking = false;
    }
  }

  onMount(() => void findMade());
  onDestroy(() => ctrl.abort());
</script>

<Modal
  label={heading}
  {onclose}
  data-testid="render-dialog"
  panelClass="max-h-full w-full max-w-2xl overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
>
  <h2 class="mb-1 text-title font-semibold text-fg-1">{heading}</h2>
  <p class="mb-3 text-meta text-fg-2">{title}</p>

  {#if finished && render?.file_url}
    <div class="flex flex-col gap-3" data-testid="render-done">
      <VideoPlayer
        src={resolveApiUrl(render.file_url)}
        media="video"
        label="The finished video of {title}"
        width={facts?.width ?? null}
        height={facts?.height ?? null}
      />
      <p class="text-meta text-fg-2 tabular-nums" data-testid="render-facts">
        {formatDuration(render.duration_s)}, {formatBytes(render.size_bytes)}
      </p>
      <div class="flex flex-wrap justify-end gap-2">
        <!-- eslint-disable svelte/no-navigation-without-resolve -- the served file of the render, not a page of the app -->
        <a
          class="btn btn-primary touch:min-h-11"
          href={resolveApiUrl(render.file_url)}
          download
          data-testid="render-download"
        >
          Download video
        </a>
        <Button class="touch:min-h-11" onclick={restart} data-testid="render-again">
          Make another video
        </Button>
        <Button class="touch:min-h-11" onclick={onclose}>Close</Button>
      </div>
    </div>
  {:else}
    <fieldset class="mb-3 flex flex-col gap-1">
      <legend class="mb-1 text-meta text-fg-2">Shape</legend>
      {#each Object.entries(PRESETS) as [id, p] (id)}
        <label
          class="flex min-h-9 items-center gap-2 rounded-control px-2 hover:bg-surface-2 touch:min-h-11"
          title={following
            ? 'The shape cannot change while the video is made'
            : undefined}
        >
          <input
            type="radio"
            disabled={looking || following}
            {name}
            value={id}
            bind:group={chosen}
            data-testid="render-preset"
          />
          <span class="text-body text-fg-1">{p.label}</span>
        </label>
      {/each}
    </fieldset>

    {#if render?.status === 'stale'}
      <p class="mb-3 text-body text-warn-text" role="status" data-testid="render-stale">
        This video is out of date: a photo in it is no longer available. Make the video
        again to get a new one.
      </p>
    {:else if render?.status === 'failed'}
      <p class="mb-3 text-body text-danger-text" role="alert" data-testid="render-failed">
        The video was not made. {reason
          ? `${reason.charAt(0).toUpperCase()}${reason.slice(1).replace(/\.$/, '')}.`
          : 'Try again in a moment.'}
      </p>
    {:else if following}
      <p class="mb-3 text-body text-fg-2" role="status" data-testid="render-status">
        {render ? RENDER_STATUS_WORDS[render.status] : 'Starting'}
      </p>
    {/if}
    {#if lookError}
      <div class="mb-3">
        <ErrorState
          title="Earlier videos could not be read"
          message={apiErrorText(lookError)}
        />
      </div>
    {/if}
    {#if error}
      <div class="mb-3">
        <ErrorState
          title="The video could not be started"
          message={apiErrorText(error)}
        />
      </div>
    {/if}

    <div class="flex justify-end gap-2">
      <Button class="touch:min-h-11" onclick={onclose}>Cancel</Button>
      <Button
        class="touch:min-h-11"
        variant="primary"
        loading={looking || following}
        onclick={() => void make()}
        data-testid="render-start"
      >
        Make video
      </Button>
    </div>
  {/if}
</Modal>
