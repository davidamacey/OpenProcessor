<script lang="ts">
  /**
   * One video of a share, played in a plain `<video>` over the served `file_url`. The answer of
   * the playback route decides everything: `ready` plays the file, `preparing` shows the served
   * words and asks again after `retry_after_s`, `failed` shows the served words and no player.
   * Download is offered only when the caller passes a served download address.
   */
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { SharedVideoPlayback } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { apiErrorText } from '$lib/api_errors';
  import { getSharedVideoPlayback } from '$lib/api_sharing';

  interface Props {
    /** `SharedPhoto.playback_url`: where to ask how to play this video. */
    playbackUrl: string;
    /** The served video download address, or null when the share allows none. */
    downloadUrl: string | null;
    label: string;
  }
  let { playbackUrl, downloadUrl, label }: Props = $props();

  let playback = $state.raw<SharedVideoPlayback | null>(null);
  let failure = $state<string | null>(null);

  $effect(() => {
    const url = playbackUrl;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    playback = null;
    failure = null;
    const ask = (): void => {
      getSharedVideoPlayback(url, controller.signal).then(
        (p) => {
          if (controller.signal.aborted) return;
          playback = p;
          if (p.state === 'preparing' && p.retry_after_s) {
            timer = setTimeout(ask, p.retry_after_s * 1000);
          }
        },
        (e: unknown) => {
          if (!controller.signal.aborted) failure = apiErrorText(e);
        },
      );
    };
    ask();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  });
</script>

<div
  class="flex size-full min-h-0 flex-col items-center justify-center gap-2"
  data-testid="shared-video"
>
  {#if failure}
    <p class="text-body text-danger-text" role="alert" data-testid="shared-video-error">
      {failure}
    </p>
  {:else if !playback}
    <Skeleton block class="h-48 w-full max-w-xl" />
  {:else if playback.state === 'ready' && playback.file_url}
    <!-- a shared clip has no caption track to serve -->
    <!-- svelte-ignore a11y_media_has_caption -->
    <video
      class="max-h-full max-w-full rounded-card bg-black"
      src={resolveApiUrl(playback.file_url)}
      poster={resolveApiUrl(playback.poster_url)}
      aria-label={label}
      controls
      playsinline
      preload="metadata"
      data-testid="shared-video-player"
    ></video>
  {:else}
    <p
      class="flex items-center gap-2 text-body text-fg-1"
      role={playback.state === 'failed' ? 'alert' : 'status'}
      data-testid="shared-video-{playback.state}"
    >
      <Icon
        name={playback.state === 'failed' ? 'no-photo' : 'loader-circle'}
        size={16}
        class={playback.state === 'failed' ? '' : 'animate-spin'}
      />
      {playback.words}
    </p>
  {/if}
  {#if downloadUrl}
    <!-- eslint-disable svelte/no-navigation-without-resolve -- the file is served by the API, not a SvelteKit route -->
    <a
      class="btn btn-sm"
      href={resolveApiUrl(downloadUrl)}
      download
      data-testid="shared-video-download"
    >
      <Icon name="download" size={14} />
      Download
    </a>
    <!-- eslint-enable svelte/no-navigation-without-resolve -->
  {/if}
</div>
