<script lang="ts">
  /**
   * Places: where the photos were taken. Three views of the same library: the places as cover
   * cards (countries, then the regions and towns inside, or the landmarks), the map of every photo with a
   * location, and the GPS tracks. The view and the steps down into a country are in the
   * address, so a place can be shared and Back steps out of it.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import PlacesList from '$components/library/places/PlacesList.svelte';
  import PlacesMap from '$components/library/places/PlacesMap.svelte';
  import TracksList from '$components/library/places/TracksList.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { landmarksOf, trailOf, trailSearch } from '$lib/library/placesTrail';
  import { backLabel } from '$lib/projectPaths';

  const VIEWS = ['places', 'map', 'tracks'] as const;
  type View = (typeof VIEWS)[number];

  const view = $derived<View>(
    VIEWS.find((v) => v === page.url.searchParams.get('view')) ?? 'places',
  );
  const trail = $derived(trailOf(page.url.searchParams));
  const landmarks = $derived(landmarksOf(page.url.searchParams));
  const scope = $derived(
    `${view}|${trail.map((s) => s.key).join('>')}|${landmarks ? 'landmarks' : 'areas'}`,
  );

  // The count a view reports about itself, shown under the title only for the view it was
  // read for (a count of the old view never lingers after a switch).
  let summary = $state<{ scope: string; text: string } | null>(null);
  const description = $derived(summary?.scope === scope ? summary.text : undefined);
  const onloaded = (text: string): void => {
    summary = { scope, text };
  };

  // One step up the trail; the breadcrumb below the title still shows every step.
  const back = $derived.by(() => {
    if (view !== 'places' || trail.length === 0) return undefined;
    const up = trail.slice(0, -1);
    const search = trailSearch(up);
    return {
      label: up.at(-1)?.name ?? backLabel('/library/places'),
      href: libraryHref('/library/places') + (search ? `?${search}` : ''),
    };
  });

  function show(next: string): void {
    const query = next === 'places' ? '' : `?view=${next}`;
    void goto(resolve((libraryHref('/library/places') + query) as '/'));
  }
</script>

<PageShell width="full">
  <PageHeader title="Places" {description} {back}>
    {#snippet actions()}
      <Segmented
        label="Show"
        value={view}
        onchange={show}
        options={[
          { value: 'places', label: 'Places', icon: 'location' },
          { value: 'map', label: 'Map', icon: 'map' },
          { value: 'tracks', label: 'Tracks', icon: 'track' },
        ]}
      />
    {/snippet}
  </PageHeader>

  {#if view === 'map'}
    <PlacesMap />
  {:else if view === 'tracks'}
    <TracksList {onloaded} />
  {:else}
    <PlacesList {trail} {landmarks} {onloaded} />
  {/if}
</PageShell>
