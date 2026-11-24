<script lang="ts">
  /**
   * Text on objects: the groups of items that carry one text, a search by reading, and the
   * privacy mode. Each is its own route, so reload and Back work; the photos of one group
   * belong to the Groups tab.
   *
   * Docs read: SvelteKit routing, nested layouts (svelte.dev/docs/kit/routing#layout).
   */
  import { page } from '$app/state';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Tabs from '$components/ui/Tabs.svelte';
  import { projectHref } from '$lib/projectPaths';

  let { children } = $props();

  const TABS = [
    { id: 'groups', path: '/identity_text', label: 'Groups' },
    { id: 'search', path: '/identity_text/search', label: 'Search' },
    { id: 'privacy', path: '/identity_text/privacy', label: 'Privacy' },
  ] as const;
  const current = $derived(
    TABS.find((t) => t.id !== 'groups' && page.url.pathname.endsWith(t.path))?.id ??
      'groups',
  );
</script>

<PageShell>
  <PageHeader
    title="Text on objects"
    description="The text found on your objects, grouped by what it says. Search it, or choose whether it is stored at all."
  />
  <Tabs
    label="Text on objects"
    value={current}
    items={TABS.map((t) => ({ id: t.id, label: t.label, href: projectHref(t.path) }))}
  />
  <div class="mt-4">
    {@render children()}
  </div>
</PageShell>
