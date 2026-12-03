<script lang="ts">
  /**
   * One video of the library, played beside its route on the map. The page reads the video;
   * `VideoOnMap` asks what to play, reads the route and joins the player to the dot. Videos stay
   * out of the timeline: this page opens from a track.
   */
  import { untrack } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import VideoOnMap from '$components/library/video/VideoOnMap.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { VideoDetail } from '$contracts/ts/libraryWire';
  import { getVideo } from '$lib/api_libraryVideo';
  import { ACTS } from '$lib/library/bulkActions';
  import { runAct } from '$lib/library/libraryActs';
  import { libraryHref } from '$lib/library/libraryUrl';

  const imageId = $derived(page.params.imageId ?? '');
  let status = $state<'loading' | 'failed' | 'ready'>('loading');
  let error = $state<unknown>(null);
  let video = $state<VideoDetail | null>(null);
  let source = $state<string | null>(null);
  let ctrl = new AbortController();
  let trashing = $state(false);

  /** A video goes to the trash as a photo does: at once, with the served count and Undo. */
  async function trash(): Promise<void> {
    if (trashing) return;
    trashing = true;
    const ok = await runAct(
      ACTS.trash,
      [{ image_ids: [imageId], filter: null, buckets: null }],
      () => undefined,
    );
    trashing = false;
    if (ok) await goto(resolve(libraryHref('/library/videos') as '/'));
  }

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

  // A video opens from its track, so the track is where Back goes; a video the server serves no
  // track for hangs under Places.
  const back = $derived(
    video?.track_id
      ? {
          label: 'Track',
          href: libraryHref(`/library/tracks/${encodeURIComponent(video.track_id)}`),
        }
      : { label: 'Places', href: libraryHref('/library/places') },
  );

  $effect(() => {
    const id = imageId;
    untrack(() => void load(id));
    return () => ctrl.abort();
  });
</script>

<PageShell width="full">
  <PageHeader
    title={video?.file_name ?? 'Video'}
    titleLoading={status === 'loading'}
    {back}
  >
    {#snippet meta()}
      {#if video?.codec_label}<Chip>{video.codec_label}</Chip>{/if}
      {#if source}<Chip>{source}</Chip>{/if}
    {/snippet}
    {#snippet actions()}
      {#if video}
        <Button
          icon="trash"
          loading={trashing}
          data-testid="video-trash"
          onclick={() => void trash()}
        >
          Move to trash
        </Button>
      {/if}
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
      onretry={() => void load(imageId)}
    />
  {:else if video}
    {#key imageId}
      <VideoOnMap {video} {imageId} bind:source />
    {/key}
  {/if}
</PageShell>
