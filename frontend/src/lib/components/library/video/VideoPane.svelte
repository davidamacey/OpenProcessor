<script lang="ts">
  /**
   * A video in the photo viewer: the player (poster, scrubbing previews, captions), where its
   * analysis stands, the moments of the search that opened it (the player opens at the best one),
   * the people seen in it, the plates read in it and, when it has a track, the way to its map. Reads the video itself
   * (`GET {L}/videos/{image_id}`); the words are the server's. While the video is analyzed it is read again, and what
   * the run made is read when it ends, with the player left in place.
   */
  import { untrack } from 'svelte';
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    VideoAnalyseSkipped,
    VideoAnalyseStarted,
    VideoDetail,
  } from '$contracts/ts/libraryWire';
  import { getVideo } from '$lib/api_libraryVideo';
  import { libraryHref, videoPath } from '$lib/library/libraryUrl';
  import AnalysedWithLine from './AnalysedWithLine.svelte';
  import { createAnalysisFollow } from './analysisFollow.svelte';
  import AnalysisNote from './AnalysisNote.svelte';
  import AnalysisRunLines from './AnalysisRunLines.svelte';
  import { ANALYSE_WITH_LABEL, openAnalyseWith } from './openAnalyseWith';
  import VideoMomentsPanel from './VideoMomentsPanel.svelte';
  import { momentToOpenAt } from './videoOpening';
  import VideoPeoplePanel from './VideoPeoplePanel.svelte';
  import VideoPlatesPanel from './VideoPlatesPanel.svelte';
  import VideoPlayerPane from './VideoPlayerPane.svelte';

  interface Props {
    /** The item's `image_id`. */
    imageId: string;
    /** The words of the search that opened the video: its moments are listed and opened at. */
    q?: string | null;
    /** The second of the search hit that was pressed: the player opens there. */
    at?: number | null;
  }
  let { imageId, q = null, at = null }: Props = $props();

  let status = $state<'loading' | 'failed' | 'ready'>('loading');
  let error = $state<unknown>(null);
  let video = $state.raw<VideoDetail | null>(null);
  let pane = $state<VideoPlayerPane>();
  let ready = $state(false);
  let opening = $state<number | null>(null);

  const follow = createAnalysisFollow({
    imageId: () => imageId,
    analysis: () => (video?.image_id === imageId ? video.analysis : null),
    onvideo: (got) => (video = got),
    onend: () => pane?.rereadCover(),
  });

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      const got = await getVideo(imageId, signal);
      if (signal?.aborted) return;
      video = got;
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  /** An "Analyze again with" run was started: follow it, and read where the video stands now. */
  async function analysisStarted(
    answer: VideoAnalyseStarted | VideoAnalyseSkipped,
  ): Promise<void> {
    follow.started(answer);
    try {
      video = await getVideo(imageId);
    } catch (e) {
      error = e;
      status = 'failed';
    }
  }

  $effect(() => {
    void imageId;
    ready = false;
    opening = untrack(() => at);
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  // The player opens at the best moment once it has its metadata: a seek before that has no
  // effect.
  $effect(() => {
    if (!ready || opening === null) return;
    void pane?.seek(opening);
    opening = null;
  });
</script>

<div
  class="mx-auto flex w-full max-w-4xl flex-col gap-4 p-3 pb-16 md:p-4 md:pb-16"
  data-testid="video-pane"
>
  {#if status === 'loading'}
    <div data-testid="video-pane-loading">
      <Skeleton block class="aspect-video w-full" />
    </div>
  {:else if status === 'failed'}
    <ErrorState title="This video did not load" {error} onretry={() => void load()} />
  {:else if video}
    {#key imageId}
      <VideoPlayerPane
        bind:this={pane}
        {video}
        {imageId}
        onmetadata={() => (ready = true)}
      />
    {/key}
    <AnalysisNote analysis={video.analysis} />
    <AnalysisRunLines {follow} />
    <AnalysedWithLine analysed={video.analysed_with} />
    {#key follow.ends}
      {#if q}
        <VideoMomentsPanel
          {imageId}
          {q}
          onseek={(t) => void pane?.seek(t)}
          onfirst={(t) => {
            // Only the first read moves the player: a re-read must not jump a playing video.
            if (follow.ends === 0) opening = momentToOpenAt(at, t);
          }}
        />
      {/if}
      <VideoPeoplePanel {imageId} onseek={(t) => void pane?.seek(t)} />
      <VideoPlatesPanel {imageId} onseek={(t) => void pane?.seek(t)} />
    {/key}
    <div class="flex flex-wrap gap-2">
      <button
        type="button"
        class="btn touch:min-h-11"
        data-testid="video-analyse-with"
        onclick={() =>
          openAnalyseWith(
            { image_ids: [imageId], filter: null, buckets: null },
            (answer) => void analysisStarted(answer),
          )}
      >
        <Icon name="refresh-cw" size={16} />
        {ANALYSE_WITH_LABEL}
      </button>
      {#if video.has_track}
        <a
          class="btn touch:min-h-11"
          href={resolve(libraryHref(videoPath(imageId)) as '/')}
          data-testid="video-on-map-link"
        >
          <Icon name="map" size={16} />
          Show on the map
        </a>
      {/if}
    </div>
  {/if}
</div>
