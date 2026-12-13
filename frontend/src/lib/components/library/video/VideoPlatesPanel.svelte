<script lang="ts">
  /**
   * The plates read in one video, by vehicle track: the plate text, how sure the readers are (the
   * server's words), when the vehicle is in view and the kept still the plate was read on with
   * the plate box drawn on it, under the served blur and cover. Pressing a plate moves the player to the second the vehicle came
   * into view. Nothing is drawn while plate reading is off or no plate was read in the video.
   */
  import { onMount } from 'svelte';
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { VideoPlate, VideoPlates } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { structuredDetail } from '$lib/api_errors';
  import { getVideoPlates } from '$lib/api_libraryVideo';
  import { plateTextWords as words } from '$lib/plateText/wordsStore.svelte';
  import { formatClock } from './VideoRouteMap.svelte';

  interface Props {
    imageId: string;
    /** Moves the player to a second. */
    onseek: (t: number) => void;
  }
  let { imageId, onseek }: Props = $props();

  /** The served code of the refusal that says plate reading is off for the library. */
  const OFF = 'plate_text_off';

  let status = $state<'loading' | 'failed' | 'off' | 'ready'>('loading');
  let error = $state<unknown>(null);
  let plates = $state.raw<VideoPlates | null>(null);

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      plates = await getVideoPlates(imageId, signal);
      if (signal?.aborted) return;
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      status = structuredDetail(e)?.error === OFF ? 'off' : 'failed';
      if (status === 'failed') error = e;
    }
  }

  onMount(() => void words.ensure());
  $effect(() => {
    void imageId;
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  const when = (p: VideoPlate): string =>
    `${formatClock(p.start_s)} to ${formatClock(p.end_s)}`;
  /** The served words for how sure the readers are: their disagreement first, else the tier. */
  const sure = (p: VideoPlate): string =>
    p.reading.agreement === 'disagree'
      ? words.agreement('disagree').label
      : p.reading.tier
        ? words.tier(p.reading.tier).label
        : '';
</script>

{#if status === 'loading'}
  <div data-testid="video-plates-loading"><Skeleton block class="h-12" /></div>
{:else if status === 'failed'}
  <ErrorState title="The plates did not load" {error} onretry={() => void load()} />
{:else if status === 'ready' && plates && plates.tracks.length > 0}
  <section
    class="flex flex-col gap-2"
    aria-labelledby="video-plates-title"
    data-testid="video-plates"
  >
    <h2 id="video-plates-title" class="text-title font-semibold text-fg-1">
      Plates in this video
    </h2>
    <ul class="flex flex-col gap-2">
      {#each plates.tracks as p (`${p.track_no}:${p.reading.text}`)}
        {@const [x1, y1, x2, y2] = p.box}
        <li data-testid="video-plate" data-track={p.track_no}>
          <button
            type="button"
            class="flex w-full items-center gap-3 rounded-card border border-line bg-surface-1 p-2 text-left hover:bg-surface-2 touch:min-h-11"
            title="Play from here"
            onclick={() => onseek(p.start_s)}
          >
            <span
              class="relative flex h-14 w-24 shrink-0 items-center justify-center overflow-hidden rounded-chip bg-surface-2"
            >
              {#if p.still_url}
                <span class="relative inline-block max-h-full max-w-full">
                  <img
                    src={resolveApiUrl(p.still_url)}
                    alt=""
                    class="block max-h-14 max-w-24 object-contain"
                    loading="lazy"
                  />
                  <span
                    class="absolute rounded-chip border-2 border-success"
                    style:left="{x1 * 100}%"
                    style:top="{y1 * 100}%"
                    style:width="{(x2 - x1) * 100}%"
                    style:height="{(y2 - y1) * 100}%"
                    data-testid="video-plate-box"
                  ></span>
                  <RedactLayer boxes={p.redact} pending={p.redact_pending} />
                </span>
              {:else}
                <Icon name="car" size={24} class="text-fg-3" />
              {/if}
            </span>
            <span class="flex min-w-0 flex-col gap-0.5">
              <code class="truncate text-body font-medium text-fg-1">
                {p.reading.text}
              </code>
              <span class="text-meta text-fg-2 tabular-nums">
                {when(p)}{sure(p) ? ` · ${sure(p)}` : ''}
              </span>
            </span>
          </button>
        </li>
      {/each}
    </ul>
  </section>
{/if}
