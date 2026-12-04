<script lang="ts">
  /**
   * Play and pause for one music track, with a native `<audio>` element that streams the served
   * audio (byte ranges, so Safari plays it). Starting one track stops any other preview on the page.
   */
  import { onDestroy } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import { musicAudioUrl } from '$lib/api_libraryMemories';
  import { claimSolo } from './soloAudio';

  interface Props {
    trackId: string;
    title: string;
  }
  let { trackId, title }: Props = $props();

  let audio: HTMLAudioElement | undefined = $state();
  let playing = $state(false);
  let failed = $state(false);
  let release: (() => void) | null = null;

  function stop(): void {
    audio?.pause();
    playing = false;
    release?.();
    release = null;
  }

  async function toggle(): Promise<void> {
    if (!audio) return;
    if (playing) {
      stop();
      return;
    }
    failed = false;
    release = claimSolo(stop);
    playing = true;
    try {
      await audio.play();
    } catch {
      failed = true;
      stop();
    }
  }

  onDestroy(stop);
</script>

<!-- No browser controls: the button beside it is the control. -->
<audio
  bind:this={audio}
  src={musicAudioUrl(trackId)}
  preload="none"
  onended={stop}
  onerror={() => {
    failed = true;
    stop();
  }}
></audio>
<Button
  size="sm"
  variant="ghost"
  icon={playing ? 'pause' : 'play'}
  aria-label={playing ? `Pause ${title}` : `Play ${title}`}
  title={failed ? 'The track did not play. Try again in a moment.' : undefined}
  class="touch:min-h-11 touch:min-w-11"
  onclick={() => void toggle()}
  data-testid="track-preview"
/>
