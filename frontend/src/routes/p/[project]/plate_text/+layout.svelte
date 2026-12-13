<script lang="ts">
  /**
   * Plate text: the groups of items that carry one text, a search by reading, and the
   * privacy settings. Each is its own route, so reload and Back work; the photos of one group
   * belong to the Groups tab.
   *
   * Docs read: SvelteKit routing, nested layouts (svelte.dev/docs/kit/routing#layout).
   */
  import { onMount } from 'svelte';
  import { page } from '$app/state';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Tabs from '$components/ui/Tabs.svelte';
  import { createPrivacyController } from '$lib/privacy/privacyController.svelte';
  import { projectHref } from '$lib/projectPaths';

  let { children } = $props();

  const TABS = [
    { id: 'groups', path: '/plate_text', label: 'Groups' },
    { id: 'search', path: '/plate_text/search', label: 'Search' },
    { id: 'privacy', path: '/plate_text/privacy', label: 'Privacy' },
  ] as const;
  // With text not stored, Groups and Search can only be empty: only Privacy stays open.
  const privacy = createPrivacyController();
  onMount(() => {
    void privacy.load();
    return () => privacy.dispose();
  });
  const stored = $derived(privacy.settings?.effective_mode !== 'off');
  const current = $derived(
    TABS.find((t) => t.id !== 'groups' && page.url.pathname.endsWith(t.path))?.id ??
      'groups',
  );
</script>

<PageShell>
  <PageHeader
    title="Plate text"
    description="The text found on your objects, grouped by what it says. Search it, or choose whether it is stored at all."
  />
  <Tabs
    label="Plate text"
    value={current}
    items={TABS.map((t) => ({
      id: t.id,
      label: t.label,
      href: projectHref(t.path),
      disabled: !stored && t.id !== 'privacy',
    }))}
  />
  <div class="mt-4">
    {@render children()}
  </div>
</PageShell>
