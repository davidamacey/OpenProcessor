<script lang="ts">
  /**
   * Play and pause for one music track, with a native `<audio>` element that streams the served
   * audio (byte ranges, so Safari plays it). Starting one track stops any other preview on the page.
   *
   * A starter track the server has not downloaded yet answers 409 `playable_not_ready`, which an
   * `<audio>` element can only report as a failure. The press that hits it (the first play of a
   * starter track of a library) is not lost: the button shows it is fetching, asks again every few
   * seconds for a bounded time, and plays the track once it is served.
   */
  import { onDestroy } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import { musicAudioState, musicAudioUrl } from '$lib/api_libraryMemories';
  import { ApiError, structuredErrorCode } from '$lib/api_errors';
  import { releasesMedia } from '$lib/library/mediaRelease';
  import { toastStore } from '$stores/toast.svelte';
  import { claimSolo } from './soloAudio';

  /** How often a fetching track is asked again, and how long the wait lasts at most. */
  const FETCH_POLL_MS = 3000;
  const FETCH_WAIT_MS = 5 * 60_000;

  interface Props {
    trackId: string;
    title: string;
  }
  let { trackId, title }: Props = $props();

  let audio: HTMLAudioElement | undefined = $state();
  let phase = $state<'idle' | 'playing' | 'fetching'>('idle');
  let failed = $state(false);
  /** The served sentence of a track nothing here would fetch. */
  let why = $state<string | null>(null);
  let release: (() => void) | null = null;
  /** The wait of a failed press; set while one runs, so a second failure signal joins it. */
  let wait: AbortController | null = null;

  function stop(): void {
    wait?.abort();
    wait = null;
    audio?.pause();
    phase = 'idle';
    release?.();
    release = null;
  }

  function giveUp(): void {
    failed = true;
    stop();
  }

  function pause(ms: number, signal: AbortSignal): Promise<void> {
    return new Promise((resolve) => {
      const timer = setTimeout(resolve, ms);
      signal.addEventListener(
        'abort',
        () => {
          clearTimeout(timer);
          resolve();
        },
        { once: true },
      );
    });
  }

  /** The element failed: find out whether the server is still fetching the file, wait for it, and
   *  play; any other cause is a plain failure. */
  async function explain(): Promise<void> {
    if (!audio || phase !== 'playing' || wait) return;
    const ctl = new AbortController();
    wait = ctl;
    const deadline = Date.now() + FETCH_WAIT_MS;
    try {
      let state = await musicAudioState(trackId, ctl.signal);
      if (ctl.signal.aborted) return;
      if (state === 'ready') return giveUp();
      phase = 'fetching';
      toastStore.info(
        `Fetching "${title}" for its first play. It starts when it arrives.`,
      );
      while (state === 'fetching' && Date.now() < deadline) {
        await pause(FETCH_POLL_MS, ctl.signal);
        if (ctl.signal.aborted) return;
        state = await musicAudioState(trackId, ctl.signal);
        if (ctl.signal.aborted) return;
      }
      if (state === 'fetching') return giveUp();
      phase = 'playing';
      wait = null;
      audio.load();
      await audio.play();
    } catch (e) {
      if (ctl.signal.aborted) return;
      sayWhy(e);
      giveUp();
    }
  }

  /** A feature the server has off refuses with the sentence to show; other failures have none. */
  function sayWhy(e: unknown): void {
    if (!(e instanceof ApiError) || structuredErrorCode(e.body) !== 'feature_off') return;
    why = e.detail;
    if (why) toastStore.info(why);
  }

  async function toggle(): Promise<void> {
    if (!audio) return;
    if (phase !== 'idle') {
      stop();
      return;
    }
    failed = false;
    why = null;
    release = claimSolo(stop);
    phase = 'playing';
    try {
      await audio.play();
    } catch {
      await explain();
    }
  }

  onDestroy(stop);
</script>

<!-- No browser controls: the button beside it is the control. -->
<audio
  bind:this={audio}
  use:releasesMedia
  src={musicAudioUrl(trackId)}
  preload="none"
  onended={stop}
  onerror={() => void explain()}
></audio>
<Button
  size="sm"
  variant="ghost"
  icon={phase === 'playing' ? 'pause' : 'play'}
  loading={phase === 'fetching'}
  aria-label={phase === 'fetching'
    ? `Fetching ${title}`
    : phase === 'playing'
      ? `Pause ${title}`
      : `Play ${title}`}
  title={why ?? (failed ? 'The track did not play. Try again in a moment.' : undefined)}
  class="touch:min-h-11 touch:min-w-11"
  onclick={() => void toggle()}
  data-testid="track-preview"
/>
