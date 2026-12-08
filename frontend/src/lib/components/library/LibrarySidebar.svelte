<script lang="ts">
  /**
   * The library's sidebar: every gallery screen from `navEntries.ts`, in its group, with the
   * served count beside the entries that have one (an entry with nothing in it shows no badge, as
   * its page says so). The current screen is the entry whose path
   * is the longest prefix of the page. A group collapses (the group holding the current page
   * stays open) and stays collapsed for the tab. Below 768px `SidebarNav` turns it into a select.
   */
  import { page } from '$app/state';
  import CommandPalette from '$components/library/palette/CommandPalette.svelte';
  import SidebarNav, { type SidebarGroup } from '$components/ui/SidebarNav.svelte';
  import type { LibrarySummary } from '$contracts/ts/libraryWire';
  import { formatCount } from '$lib/format/count';
  import { sidebarGroups } from '$lib/library/sidebarGroups.svelte';
  import { libraryHref, libraryPathOf } from '$lib/library/libraryUrl';
  import {
    LIBRARY_NAV_GROUPS,
    currentEntryId,
    entriesFor,
  } from '$lib/library/navEntries';
  import { isAdminSession } from '$lib/settings/sessionRole';

  interface Props {
    /** The served totals; null until they load (no count is shown then). */
    summary: LibrarySummary | null;
  }
  let { summary }: Props = $props();

  const current = $derived(
    currentEntryId(libraryPathOf(page.url.pathname) ?? '/library', page.route.id),
  );
  const entries = $derived(entriesFor(isAdminSession(page.data), current));
  const groups = $derived<SidebarGroup[]>(
    LIBRARY_NAV_GROUPS.map((g) => ({
      id: g.id,
      heading: g.heading,
      items: entries
        .filter((e) => e.group === g.id)
        .map((e) => ({
          id: e.id,
          label: e.label,
          href: libraryHref(e.path),
          icon: e.icon,
          ...(e.count && summary && summary[e.count] > 0
            ? { count: formatCount(summary[e.count]) }
            : {}),
        })),
    })),
  );
</script>

<CommandPalette />
<SidebarNav
  {groups}
  {current}
  label="Library"
  selectLabel="Library section"
  inlineLabel
  collapsed={sidebarGroups.collapsed}
  onToggle={(id, open) => sidebarGroups.setOpen(id, open)}
/>
