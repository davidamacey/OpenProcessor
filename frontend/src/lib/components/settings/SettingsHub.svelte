<script lang="ts">
  /**
   * The one layout of every settings screen: the person's account, their preferences, the
   * project's settings and, for an administrator, the people and the audit log. The top bar stays
   * (the project shell's, or `SettingsFrame` for the screens outside a project). At the top left is
   * the close control, "Back to <where you came from>" (`$lib/settings/hubOrigin`), the same on
   * every screen. From md the sections are a left sidebar over the content; below md they are a
   * list that opens one section, with a back control to the list (the list-then-detail pattern of
   * GitHub, Google Account and the phone Settings apps), the list being the same address with
   * `?menu`. The sidebar search (`/` focuses it) filters the whole nav; a section the backend does
   * not serve is absent, not disabled. Each project page shows its scope as a badge.
   *
   * Docs read: SvelteKit nested layouts (svelte.dev/docs/kit/routing#layout), Svelte MediaQuery
   * (svelte.dev/docs/svelte/svelte-reactivity#MediaQuery), WAI-ARIA APG navigation landmarks.
   */
  import type { Snippet } from 'svelte';
  import { MediaQuery } from 'svelte/reactivity';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import Badge from '$components/ui/Badge.svelte';
  import BackButton from '$components/ui/BackButton.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Kbd from '$components/ui/Kbd.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import SidebarNav from '$components/ui/SidebarNav.svelte';
  import type { SessionInfo } from '$lib/api_account';
  import { kindOf } from '$lib/projects/projectKind';
  import { hubCurrent, hubGroups } from '$lib/settings/hubNav';
  import { closeTarget, hubOrigin, originLabel } from '$lib/settings/hubOrigin';
  import { hubHomeHref, hubProject } from '$lib/settings/hubProject';
  import {
    SETTINGS_GROUP_LABELS,
    sectionOfPath,
    sectionsFor,
    type SettingsNeed,
  } from '$lib/settings/settingsNav';
  import { openVocabAvailability } from '$lib/openVocab/openVocabAvailability.svelte';
  import { packsAvailability } from '$lib/packs/packsAvailability.svelte';
  import { profilesAvailability } from '$lib/profiles/profilesAvailability.svelte';
  import { vlmAvailability } from '$lib/vlm/vlmAvailability.svelte';
  import { projectsStore } from '$stores/projects.svelte';

  let { children }: { children: Snippet } = $props();

  const project = $derived(hubProject());
  const kind = $derived(kindOf(project));
  const admin = $derived(
    (page.data as { session?: SessionInfo | null } | undefined)?.session?.user.role ===
      'admin',
  );

  // The availability probes read the project's own routes, so they run once a project is active.
  $effect(() => {
    if (!projectsStore.current) return;
    void packsAvailability.init();
    void profilesAvailability.init();
    void vlmAvailability.init();
    void openVocabAvailability.init();
  });

  const served: Record<SettingsNeed, () => boolean | null> = {
    packs: () => packsAvailability.available,
    profiles: () => profilesAvailability.available,
    vlm: () => vlmAvailability.available,
    openVocab: () => openVocabAvailability.available,
  };
  const offered = $derived(
    sectionsFor(kind).filter((s) => !s.needs || served[s.needs]() === true),
  );

  let query = $state('');
  let search: HTMLInputElement | undefined = $state();
  const groups = $derived(
    hubGroups({ admin, slug: project?.slug ?? null, sections: offered, query }),
  );
  const current = $derived(hubCurrent(page.url.pathname, page.url.search));
  const section = $derived(sectionOfPath(page.url.pathname));

  const wide =
    typeof matchMedia === 'function' ? new MediaQuery('min-width: 768px') : null;
  const showList = $derived(wide?.current === false && page.url.searchParams.has('menu'));
  const showDetail = $derived(!showList);
  const listHref = $derived(`${page.url.pathname}?menu`);

  // The recorded origin is read on every navigation inside the area; the label names the page.
  const closeHref = $derived.by(() => {
    void page.url;
    return closeTarget(hubHomeHref());
  });
  const closeLabel = $derived(originLabel(hubOrigin(), kind));

  function focusSearch(e: KeyboardEvent): void {
    if (e.key !== '/' || e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target as HTMLElement | null;
    if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
    e.preventDefault();
    search?.focus();
  }
</script>

<svelte:window onkeydown={focusSearch} />

<PageShell>
  <div class="mb-4 flex flex-wrap gap-2" data-testid="settings-close">
    <BackButton exact label={closeLabel} href={closeHref} data-testid="settings-back" />
    {#if showDetail && wide?.current === false}
      <BackButton exact label="Settings" href={listHref} data-testid="settings-to-list" />
    {/if}
  </div>

  <div class="md:flex md:gap-8">
    <aside class="mb-4 shrink-0 md:mb-0 md:w-60" data-testid="settings-sidebar">
      {#if showList || wide?.current !== false}
        <label class="relative mb-3 block">
          <span class="sr-only">Search settings</span>
          <input
            bind:this={search}
            bind:value={query}
            type="search"
            class="input w-full pr-8"
            placeholder="Search settings"
            data-testid="settings-search"
            onkeydown={(e) => {
              if (e.key === 'Escape') {
                query = '';
                search?.blur();
              }
            }}
          />
          <span class="pointer-events-none absolute top-1/2 right-2 -translate-y-1/2">
            <Kbd>/</Kbd>
          </span>
        </label>
        {#if groups.length === 0}
          <p class="px-3 text-meta text-fg-3" data-testid="settings-search-empty">
            No setting matches “{query}”.
          </p>
        {:else if wide?.current === false}
          <nav aria-label="Settings sections" data-testid="settings-list">
            {#each groups as g (g.heading)}
              <h2 class="mt-4 mb-1 px-1 text-meta font-medium text-fg-2">{g.heading}</h2>
              <ul class="overflow-hidden rounded-control border border-line bg-surface-1">
                {#each g.items as item (item.id)}
                  <li class="border-b border-line last:border-b-0">
                    <a
                      href={resolve(item.href as '/')}
                      class="flex min-h-11 items-center gap-2 px-3 py-2 text-body text-fg-1 hover:bg-surface-2"
                    >
                      <span class="min-w-0 flex-1 truncate">{item.label}</span>
                      <Icon name="chevron-right" size={14} class="shrink-0 text-fg-3" />
                    </a>
                  </li>
                {/each}
              </ul>
            {/each}
          </nav>
        {:else}
          <SidebarNav {groups} {current} label="Settings sections" collapseBelow="md" />
        {/if}
      {/if}
    </aside>

    {#if showDetail}
      <div class="min-w-0 flex-1 overflow-x-auto" data-testid="settings-content">
        {#if section}
          <div
            class="mb-3 flex items-center gap-2 text-meta text-fg-3"
            data-testid="settings-scope"
          >
            {#if SETTINGS_GROUP_LABELS[section.group] !== section.scope}
              <span>{SETTINGS_GROUP_LABELS[section.group]}</span>
            {/if}
            <Badge tone={section.scope === 'All projects' ? 'warn' : 'neutral'}>
              {section.scope}
            </Badge>
          </div>
        {/if}
        {@render children()}
      </div>
    {/if}
  </div>
</PageShell>
