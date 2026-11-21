<script lang="ts">
  /**
   * A library address with no screen of its own yet: a sidebar entry whose screen arrives in a
   * later update, the photo viewer before it lands, or an address that is no screen at all.
   * A screen's own route replaces this as soon as it exists.
   */
  import { page } from '$app/state';
  import { resolve } from '$app/paths';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import { libraryHref, libraryPathOf } from '$lib/library/libraryUrl';
  import { entryOf } from '$lib/library/navEntries';

  const path = $derived(libraryPathOf(page.url.pathname) ?? '/library');
  const entry = $derived(entryOf(path));
  const screen = $derived.by((): { title: string; known: boolean } => {
    if (path.startsWith('/library/photo/')) return { title: 'Photo', known: true };
    if (entry && entry.path !== '/library') return { title: entry.label, known: true };
    return { title: 'Page not found', known: false };
  });
</script>

<PageShell width="full">
  <PageHeader title={screen.title} />
  <EmptyState
    icon={screen.known ? (entry?.icon ?? 'library') : 'circle-help'}
    title={screen.known ? 'Coming in a later update' : 'There is no library page here'}
    description={screen.known
      ? `${screen.title} is not built yet. All your photos are in Photos.`
      : 'Check the address, or go back to your photos.'}
  >
    {#snippet action()}
      <a class="btn btn-primary" href={resolve(libraryHref('/library') as '/')}
        >Go to Photos</a
      >
    {/snippet}
  </EmptyState>
</PageShell>
