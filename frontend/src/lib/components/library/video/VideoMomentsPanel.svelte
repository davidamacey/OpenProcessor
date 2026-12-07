<script lang="ts">
  /**
   * The moments of one video that the search words matched, best first: the time and the served
   * reason (what is in the picture, text shown, words in the captions) of each. Pressing one moves
   * the player there. The first moment is handed to the caller, so the player can open at it.
   */
  import FrameTileView from '$components/library/FrameTileView.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { VideoMoments } from '$contracts/ts/libraryWire';
  import { getVideoMoments } from '$lib/api_libraryVideo';

  interface Props {
    imageId: string;
    /** The search words the moments are for. */
    q: string;
    /** Moves the player to a second. */
    onseek: (t: number) => void;
    /** The best moment's second once read; null when the video has none. */
    onfirst?: (t: number | null) => void;
  }
  let { imageId, q, onseek, onfirst }: Props = $props();

  let status = $state<'loading' | 'failed' | 'ready'>('loading');
  let error = $state<unknown>(null);
  let moments = $state.raw<VideoMoments | null>(null);

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      moments = await getVideoMoments(imageId, q, signal);
      if (signal?.aborted) return;
      status = 'ready';
      onfirst?.(moments.moments[0]?.t_s ?? null);
    } catch (e) {
      if (signal?.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  $effect(() => {
    void imageId;
    void q;
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });
</script>

<section
  class="flex flex-col gap-2"
  aria-labelledby="video-moments-title"
  data-testid="video-moments"
>
  <h2 id="video-moments-title" class="text-title font-semibold text-fg-1">
    Moments that match
  </h2>
  {#if status === 'loading'}
    <div class="flex flex-col gap-2" data-testid="video-moments-loading">
      <Skeleton block class="h-10" />
      <Skeleton block class="h-10" />
    </div>
  {:else if status === 'failed'}
    <ErrorState title="The moments did not load" {error} onretry={() => void load()} />
  {:else if moments && moments.moments.length > 0}
    <ul class="flex flex-col gap-1">
      {#each moments.moments as m (m.start_s + ':' + m.why)}
        <li>
          <button
            type="button"
            class="flex w-full items-center gap-3 rounded-control border border-line bg-surface-1 px-3 py-2 text-left hover:bg-surface-2 touch:min-h-11"
            data-testid="video-moment"
            data-t={m.t_s}
            onclick={() => onseek(m.t_s)}
          >
            <span
              class="aspect-video h-10 shrink-0 overflow-hidden rounded-chip bg-surface-2"
              data-testid="video-moment-still"
            >
              {#if m.frame}<FrameTileView
                  frame={m.frame}
                  class="relative size-full"
                />{/if}
            </span>
            <Icon name="play" size={14} class="shrink-0 text-fg-2" />
            <span class="w-14 shrink-0 text-body text-fg-1 tabular-nums">
              {m.time_words}
            </span>
            <span class="min-w-0 flex-1 truncate text-body text-fg-2" title={m.why_words}>
              {m.why_words}
            </span>
          </button>
        </li>
      {/each}
    </ul>
  {:else}
    <p class="text-body text-fg-2" data-testid="video-moments-note">
      {moments?.note}
    </p>
  {/if}
</section>
