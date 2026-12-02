<script lang="ts">
  /**
   * One video of the library, played beside its route on the map. The page reads the video;
   * `VideoOnMap` asks what to play, reads the route and joins the player to the dot. Videos stay
   * out of the timeline: this page opens from a track.
   */
  import { untrack } from 'svelte';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import MoveToTrashButton from '$components/library/MoveToTrashButton.svelte';
  import VideoOnMap from '$components/library/video/VideoOnMap.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { VideoDetail } from '$contracts/ts/libraryWire';
  import { getVideo } from '$lib/api_libraryVideo';
  import { libraryHref } from '$lib/library/libraryUrl';

  const videoId = $derived(page.params.videoId ?? '');
  let status = $state<'loading' | 'failed' | 'ready'>('loading');
  let error = $state<unknown>(null);
  let video = $state<VideoDetail | null>(null);
  let source = $state<string | null>(null);
  let ctrl = new AbortController();

  async function load(id: string): Promise<void> {
    ctrl.abort();
    const mine = (ctrl = new AbortController());
    status = 'loading';
    video = null;
    source = null;
    try {
      const got = await getVideo(id, mine.signal);
      if (mine.signal.aborted) return;
      video = got;
      status = 'ready';
    } catch (e) {
      if (mine.signal.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  $effect(() => {
    const id = videoId;
    untrack(() => void load(id));
    return () => ctrl.abort();
  });
</script>

<PageShell width="full">
  <PageHeader title={video?.file_name ?? 'Video'} titleLoading={status === 'loading'}>
    {#snippet meta()}
      {#if video?.codec_label}<Chip>{video.codec_label}</Chip>{/if}
      {#if source}<Chip>{source}</Chip>{/if}
    {/snippet}
    {#snippet actions()}
      {#if video}<MoveToTrashButton kind="video" id={videoId} />{/if}
      <a
        class="btn touch:min-h-11"
        href={resolve(libraryHref('/library/places?view=tracks') as '/')}
      >
        All tracks
      </a>
    {/snippet}
  </PageHeader>

  {#if status === 'loading'}
    <div
      class="grid gap-4 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]"
      data-testid="video-loading"
    >
      <Skeleton block class="aspect-video" />
      <Skeleton block class="h-72" />
    </div>
  {:else if status === 'failed'}
    <ErrorState
      title="This video did not load"
      {error}
      onretry={() => void load(videoId)}
    />
  {:else if video}
    {#key video.image_id}
      <VideoOnMap {video} bind:source />
    {/key}
  {/if}
</PageShell>
