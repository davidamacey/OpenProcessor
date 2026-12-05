<script lang="ts">
  /**
   * Everything shared with the signed-in person: albums grouped by who shares them (cover,
   * title, count, the served role) and the libraries shared as a partner. The two lists are
   * read separately, so one failing leaves the other readable; each has its own empty and failed
   * state, and the server's sentence is shown when it has one.
   */
  import { onDestroy } from 'svelte';
  import { resolve } from '$app/paths';
  import Card from '$components/ui/Card.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { SharedPartners, SharedWithMe } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { getSharedPartners, getSharedWithMe } from '$lib/api_sharing';
  import { plural } from '$lib/format/plural';
  import { groupByOwner, sentenceCase } from '$lib/sharing/recipient';

  let albums = $state.raw<SharedWithMe | null>(null);
  let partners = $state.raw<SharedPartners | null>(null);
  let albumsFailure = $state<unknown>(null);
  let partnersFailure = $state<unknown>(null);
  let attempt = $state(0);

  let controller: AbortController | null = null;
  $effect(() => {
    void attempt;
    controller?.abort();
    const mine = (controller = new AbortController());
    albums = partners = null;
    albumsFailure = partnersFailure = null;
    getSharedWithMe(mine.signal).then(
      (a) => {
        if (!mine.signal.aborted) albums = a;
      },
      (e: unknown) => {
        if (!mine.signal.aborted) albumsFailure = e;
      },
    );
    getSharedPartners(mine.signal).then(
      (p) => {
        if (!mine.signal.aborted) partners = p;
      },
      (e: unknown) => {
        if (!mine.signal.aborted) partnersFailure = e;
      },
    );
  });
  onDestroy(() => controller?.abort());

  const groups = $derived(albums ? groupByOwner(albums.albums) : []);
</script>

<Section title="Albums" description="Grouped by the person who shares them.">
  {#if albumsFailure}
    <ErrorState
      title="The shared albums did not load"
      error={albumsFailure}
      onretry={() => attempt++}
    />
  {:else if !albums}
    <Skeleton lines={4} />
  {:else if albums.albums.length === 0}
    <EmptyState
      icon="album"
      title="No albums are shared with you"
      description={albums.sentence ?? undefined}
    />
  {:else}
    <div class="flex flex-col gap-6" data-testid="shared-albums">
      {#each groups as group (group.owner)}
        <div data-testid="shared-owner">
          <h3 class="mb-2 text-body font-medium text-fg-2">{group.owner}</h3>
          <ul class="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
            {#each group.albums as album (album.share_id)}
              <li class="min-w-0">
                <a
                  class="block rounded-card focus-visible:outline-2"
                  href={resolve('/shared/albums/[share_id]', {
                    share_id: album.share_id,
                  })}
                  data-testid="shared-album"
                >
                  <Card padded={false} class="overflow-hidden">
                    {#if album.cover_url}
                      <img
                        src={resolveApiUrl(album.cover_url)}
                        alt=""
                        loading="lazy"
                        class="aspect-[4/3] w-full bg-surface-2 object-cover"
                      />
                    {:else}
                      <div
                        class="flex aspect-[4/3] w-full items-center justify-center bg-surface-2 text-fg-3"
                      >
                        <Icon name="no-photo" size={28} />
                      </div>
                    {/if}
                    <div class="flex flex-col gap-1 p-3">
                      <p
                        class="truncate text-title font-semibold text-fg-1"
                        title={album.title}
                      >
                        {album.title}
                      </p>
                      <div class="flex flex-wrap items-center gap-2 text-meta text-fg-2">
                        <span class="tabular-nums">
                          {plural(album.photo_count, 'photo')}
                        </span>
                        <Chip tone="info">{sentenceCase(album.role)}</Chip>
                      </div>
                    </div>
                  </Card>
                </a>
              </li>
            {/each}
          </ul>
        </div>
      {/each}
    </div>
  {/if}
</Section>

<Section title="Libraries" description="Whole libraries shared with you as a partner.">
  {#if partnersFailure}
    <ErrorState
      title="The shared libraries did not load"
      error={partnersFailure}
      onretry={() => attempt++}
    />
  {:else if !partners}
    <Skeleton lines={2} />
  {:else if partners.partners.length === 0}
    <EmptyState
      icon="library"
      title="No library is shared with you"
      description={partners.sentence ?? undefined}
    />
  {:else}
    <ul
      class="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3"
      data-testid="shared-partners"
    >
      {#each partners.partners as partner (partner.partner_id)}
        <li class="min-w-0">
          <a
            class="block rounded-card focus-visible:outline-2"
            href={resolve('/shared/partners/[partner_id]', {
              partner_id: partner.partner_id,
            })}
            data-testid="shared-partner"
          >
            <Card class="flex items-center gap-3">
              <Icon name="library" size={20} class="text-fg-3" />
              <div class="min-w-0">
                <p
                  class="truncate text-title font-semibold text-fg-1"
                  title={partner.title}
                >
                  {partner.title}
                </p>
                <p class="text-meta text-fg-2 tabular-nums">
                  {partner.owner_name === partner.title
                    ? ''
                    : `${partner.owner_name}, `}{plural(partner.n_photos, 'photo')}
                </p>
              </div>
            </Card>
          </a>
        </li>
      {/each}
    </ul>
  {/if}
</Section>
