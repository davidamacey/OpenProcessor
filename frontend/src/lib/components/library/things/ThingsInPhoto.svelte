<script lang="ts">
  /**
   * "Things in this photo" ("video" for a video), the last section of the photo info panel (mounted through the
   * `info.panel` slot): what the server recognised the photo as, each with a link to that
   * thing's photos and "Not this". Not this takes the match away at once and for good (it stays
   * after every re-run) and the message offers Undo. Labels are served; no score is shown.
   */
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { PhotoDetail, PhotoMeaning } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getPhotoThings, removeThingFromPhoto } from '$lib/api_libraryThings';
  import { runAct } from '$lib/library/libraryActs';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { mediaNoun } from '$lib/library/mediaKind';
  import { SvelteSet } from 'svelte/reactivity';

  let { photo }: { photo: PhotoDetail } = $props();
  const noun = $derived(mediaNoun(photo));

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let failure = $state('');
  let things = $state.raw<PhotoMeaning[]>([]);
  // Matches the person just rejected: gone from the list now, until the re-read confirms it.
  const hidden = new SvelteSet<string>();
  const shown = $derived(things.filter((t) => !hidden.has(t.meaning_id)));

  async function load(signal?: AbortSignal): Promise<void> {
    try {
      things = (await getPhotoThings(photo.image_id, signal)).meanings;
      hidden.clear();
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      failure = apiErrorText(e);
      status = 'failed';
    }
  }

  $effect(() => {
    void photo.image_id;
    status = 'loading';
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  async function notThis(thing: PhotoMeaning): Promise<void> {
    if (hidden.has(thing.meaning_id)) return;
    hidden.add(thing.meaning_id);
    const ok = await runAct(
      {
        write: () => removeThingFromPhoto(thing.meaning_id, photo.image_id),
        done: (photos) => `${photos} removed from ${thing.label}`,
      },
      [{ image_ids: [photo.image_id], filter: null, buckets: null }],
      () => void load(),
    );
    if (!ok) hidden.delete(thing.meaning_id);
  }

  const hrefOf = (t: PhotoMeaning): string =>
    libraryHref(`/library/things/${encodeURIComponent(t.meaning_id)}`);
</script>

<section class="px-4 py-3" aria-labelledby="info-things" data-testid="things-in-photo">
  <h2 id="info-things" class="mb-1 text-body font-semibold text-fg-1">
    Things in this {noun}
  </h2>
  {#if status === 'loading'}
    <Skeleton lines={2} class="w-40" />
  {:else if status === 'failed'}
    <div class="flex items-center gap-2" role="status">
      <p class="min-w-0 flex-1 text-meta text-warn-text" data-testid="things-failed">
        {failure}
      </p>
      <Button size="sm" variant="ghost" icon="refresh-cw" onclick={() => void load()}>
        Retry
      </Button>
    </div>
  {:else if shown.length === 0}
    <p class="text-body text-fg-3" data-testid="things-none">Nothing recognized</p>
  {:else}
    <ul class="flex flex-col gap-1" data-testid="things-list">
      {#each shown as thing (thing.meaning_id)}
        <li class="flex items-center justify-between gap-2" data-testid="thing-match">
          <a
            class="min-w-0 truncate py-0.5 text-body text-accent-text hover:underline touch:py-2.5"
            href={resolve(hrefOf(thing) as '/')}
            title={thing.label}
          >
            {thing.label}
          </a>
          <Button
            size="sm"
            variant="ghost"
            aria-label="Not this: {thing.label}"
            data-testid="thing-not-this"
            onclick={() => void notThis(thing)}
          >
            Not this
          </Button>
        </li>
      {/each}
    </ul>
  {/if}
</section>
