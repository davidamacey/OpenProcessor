<script lang="ts">
  /**
   * The people seen in one video, each with the stretches in which they are seen: pressing a
   * stretch moves the player to its start. The words (the stretch, and the sentence when no one
   * is listed) are the server's.
   */
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { VideoPeople } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { getVideoPeople } from '$lib/api_libraryVideo';

  interface Props {
    imageId: string;
    /** Moves the player to a second. */
    onseek: (t: number) => void;
  }
  let { imageId, onseek }: Props = $props();

  let status = $state<'loading' | 'failed' | 'ready'>('loading');
  let error = $state<unknown>(null);
  let people = $state.raw<VideoPeople | null>(null);

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      people = await getVideoPeople(imageId, signal);
      if (signal?.aborted) return;
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  $effect(() => {
    void imageId;
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });
</script>

<section
  class="flex flex-col gap-2"
  aria-labelledby="video-people-title"
  data-testid="video-people"
>
  <h2 id="video-people-title" class="text-title font-semibold text-fg-1">
    People in this video
  </h2>
  {#if status === 'loading'}
    <div class="flex flex-col gap-2" data-testid="video-people-loading">
      <Skeleton block class="h-12" />
    </div>
  {:else if status === 'failed'}
    <ErrorState title="The people did not load" {error} onretry={() => void load()} />
  {:else if people && people.people.length > 0}
    <ul class="flex flex-col gap-2">
      {#each people.people as p (p.person_id)}
        <li
          class="flex flex-col gap-1"
          data-testid="video-person"
          data-person-id={p.person_id}
        >
          <span class="flex items-center gap-2 text-body text-fg-1">
            {#if p.cover_url}
              <img
                src={resolveApiUrl(p.cover_url)}
                alt=""
                class="size-8 shrink-0 rounded-full object-cover"
                loading="lazy"
              />
            {:else}
              <Icon name="person" size={20} class="shrink-0 text-fg-2" />
            {/if}
            <span class="min-w-0 truncate">{p.name ?? 'Unnamed person'}</span>
          </span>
          <span class="flex flex-wrap gap-1">
            {#each p.spans as span (span.start_s)}
              <button
                type="button"
                class="rounded-chip border border-line bg-surface-1 px-2 py-1 text-meta text-fg-1 tabular-nums hover:bg-surface-2 touch:min-h-11"
                title="Play from here"
                data-testid="video-person-span"
                data-start={span.start_s}
                onclick={() => onseek(span.start_s)}
              >
                {span.words}
              </button>
            {/each}
          </span>
        </li>
      {/each}
    </ul>
  {:else if people?.note}
    <p class="text-body text-fg-2" data-testid="video-people-note">{people.note}</p>
  {/if}
</section>
