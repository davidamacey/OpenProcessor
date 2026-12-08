<script lang="ts">
  /**
   * The app's top bar: 48px (at least 48px on a touch screen, where a control is 44px), on the nav surface with elevation e2 and a backdrop blur. Left to
   * right: the menu button (below 768px), the logo, the space switch (Library | Workspace; in the
   * drawer below 768px), the project switcher, the breadcrumb, the
   * grouped nav in the order of the loop (Dashboard | Data | Workspace | Data quality | Model | Settings; a group with several pages is a
   * menu), Resources and, only while the API is down or degraded, a status link to Settings,
   * System status (a healthy API shows nothing). Below 768px the nav moves into a left Drawer. Every
   * label, group and path comes from the one table in `$lib/projectPaths`.
   *
   * The bar is tight between 768px and 1280px, so it gives up the least needed first (the
   * e2e `test_space_switch` measures that nothing overlaps or is cut at 768, 900, 1024 and
   * 1280): the space switch is icons only below xl, the kind chip on the project button is left
   * out between md and lg (the switch's icon and tooltip name the kind), the app name shows from
   * xl, and the nav and the bar tighten their padding below xl.
   */
  import { onMount } from 'svelte';
  import { page } from '$app/state';
  import { MediaQuery } from 'svelte/reactivity';
  import { resolve } from '$app/paths';
  import AboutModal from '$components/AboutModal.svelte';
  import AccountMenu from '$components/account/AccountMenu.svelte';
  import AppLogo from '$components/AppLogo.svelte';
  import ProjectSwitcher from '$components/ProjectSwitcher.svelte';
  import ResourcesMenu from '$components/ResourcesMenu.svelte';
  import SpaceSwitch from '$components/shell/SpaceSwitch.svelte';
  import Button from '$components/ui/Button.svelte';
  import Drawer from '$components/ui/Drawer.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Menu from '$components/ui/Menu.svelte';
  import {
    breadcrumbOf,
    navGroupOf,
    navGroupsFor,
    projectHref,
    sectionOf,
    type ProjectSection,
  } from '$lib/projectPaths';
  import { capabilitiesStore } from '$stores/capabilities.svelte';
  import { projectsStore } from '$stores/projects.svelte';
  import { crumbName } from '$stores/crumbName.svelte';
  import { healthNotice, healthStore } from '$stores/health.svelte';

  interface Props {
    apiBase: string;
    appName: string;
    appBadge: string;
  }
  let { apiBase, appName, appBadge }: Props = $props();

  let aboutOpen = $state(false);
  let drawerOpen = $state(false);
  // The desktop nav shows from md (768px); a drawer left open past it would cover that nav.
  const desktop =
    typeof matchMedia === 'function' ? new MediaQuery('min-width: 768px') : null;
  $effect(() => {
    if (desktop?.current) drawerOpen = false;
  });

  // A page whose feature this deployment leaves off has no nav entry (Settings, System status
  // lists it with the reason).
  onMount(() => void capabilitiesStore.ensure());
  const offSections = $derived(
    new Set<ProjectSection>(capabilitiesStore.off('training') ? ['train'] : []),
  );
  const navGroups = $derived(navGroupsFor(projectsStore.kind, offSections));
  const section = $derived(sectionOf(page.url.pathname));
  const activeGroup = $derived(section ? navGroupOf(section) : null);
  const crumbs = $derived(
    breadcrumbOf(
      page.url.pathname,
      undefined,
      crumbName.path === page.url.pathname ? crumbName.label : undefined,
    ),
  );

  // Past two crumbs the earlier ones collapse into one overflow menu, so the parent and the
  // current page stay whole (WAI-ARIA APG breadcrumb; the usual collapsed-breadcrumb pattern).
  const hiddenCrumbs = $derived(crumbs.length > 2 ? crumbs.slice(0, -2) : []);
  const shownCrumbs = $derived(crumbs.length > 2 ? crumbs.slice(-2) : crumbs);

  const ITEM =
    'relative inline-flex h-12 items-center gap-1 px-1 text-control whitespace-nowrap lg:px-2 xl:px-3 hover:text-fg-1 after:absolute after:inset-x-1 lg:after:inset-x-2 after:bottom-0 after:h-0.5 after:rounded-full';
  const itemClass = (active: boolean): string =>
    `${ITEM} ${active ? 'text-fg-1 after:bg-accent' : 'text-fg-2 after:bg-transparent'}`;

  // A healthy API shows nothing; the bar speaks only when something the app needs is missing,
  // and the full status is on Settings, System status.
  const where = $derived(apiBase || window.location.host);
  const notice = $derived(healthNotice(healthStore, where));
</script>

<header
  class="relative z-40 flex h-12 shrink-0 touch:h-auto touch:min-h-12 items-center gap-2 border-b border-line bg-surface-nav px-4 md:max-lg:gap-1 md:max-lg:px-2 xl:gap-3 shadow-e2 backdrop-blur-md xl:px-gutter"
>
  <div class="md:hidden">
    <Button
      variant="ghost"
      icon="menu"
      aria-label="Open navigation"
      data-testid="nav-open"
      onclick={() => (drawerOpen = true)}
    />
  </div>

  <div class="flex shrink-0 items-center gap-2 text-body font-semibold tracking-tight">
    <button
      type="button"
      class="flex shrink-0 items-center justify-center rounded-control border border-line-strong transition-transform duration-150 hover:scale-110 touch:min-h-11 touch:min-w-11"
      onclick={() => (aboutOpen = true)}
      aria-label="About {appName}"
      title="About {appName}"
    >
      <AppLogo class="h-6 w-6" label={appBadge} />
    </button>
    <a
      href={resolve(projectHref('/dashboard'))}
      class="hidden min-h-6 items-center hover:text-white xl:inline-flex"
    >
      {appName}
    </a>
  </div>

  <div class="shrink-0 max-md:hidden" data-testid="space-switch-bar">
    <!-- icons only until xl: the bar also holds the app name and breadcrumb from lg -->
    <div class="xl:hidden" data-testid="space-switch-compact">
      <SpaceSwitch compact />
    </div>
    <div class="max-xl:hidden" data-testid="space-switch-wide"><SpaceSwitch /></div>
  </div>
  <ProjectSwitcher />

  {#if crumbs.length}
    <nav
      class="hidden min-w-0 shrink items-center gap-1 text-control whitespace-nowrap lg:flex"
      aria-label="Breadcrumb"
      data-testid="breadcrumb"
    >
      {#if hiddenCrumbs.length}
        <Menu
          label="Earlier breadcrumb items"
          triggerIcon="ellipsis"
          triggerClass="btn-sm btn-ghost min-h-6 min-w-6 shrink-0 justify-center px-1.5 touch:min-h-11 touch:min-w-11"
          triggerTestid="breadcrumb-overflow"
          items={hiddenCrumbs.map((c, k) => ({
            id: String(k),
            label: c.label,
            href: c.href,
            disabled: !c.href,
            testid: 'breadcrumb-overflow-item',
          }))}
        />
      {/if}
      {#each shownCrumbs as crumb, k (k)}
        {#if k > 0 || hiddenCrumbs.length}<Icon
            name="chevron-right"
            size={14}
            class="shrink-0 text-fg-3"
          />{/if}
        {#if crumb.href}
          <a
            href={resolve(crumb.href as '/')}
            class="inline-flex min-h-6 min-w-6 items-center rounded-chip px-1.5 py-0.5 touch:min-h-11 hover:bg-surface-2 hover:text-fg-1 {k ===
            shownCrumbs.length - 1
              ? 'shrink-0 text-fg-1'
              : 'min-w-0 text-fg-2'}"
            aria-current={k === shownCrumbs.length - 1 ? 'page' : undefined}
            title={crumb.label}
          >
            <span class="block truncate">{crumb.label}</span>
          </a>
        {:else}
          <span
            class="max-w-48 min-w-6 truncate px-1.5 {k === shownCrumbs.length - 1
              ? 'shrink-0 text-fg-1'
              : 'text-fg-3'}"
            aria-current={k === shownCrumbs.length - 1 ? 'page' : undefined}
            title={crumb.label}
          >
            {crumb.label}
          </span>
        {/if}
      {/each}
    </nav>
  {/if}

  <span class="grow"></span>

  <nav aria-label="Primary" class="hidden items-center md:flex" data-testid="primary-nav">
    {#each navGroups as group (group.id)}
      {#if group.sections.length === 1}
        {@const only = group.sections[0]!}
        <a
          href={resolve(projectHref(`/${only.section}`))}
          class={itemClass(activeGroup === group.id)}
          aria-current={section === only.section ? 'page' : undefined}
        >
          {only.label}
        </a>
      {:else}
        <Menu
          label={group.label}
          align="start"
          current={section ?? undefined}
          triggerClass={itemClass(activeGroup === group.id)}
          items={group.sections.map((s) => ({
            id: s.section,
            label: s.label,
            href: projectHref(`/${s.section}`),
          }))}
        />
      {/if}
    {/each}
  </nav>

  <ResourcesMenu />
  <AccountMenu onabout={() => (aboutOpen = true)} />

  <!-- The live region is always present, so a notice that appears is announced. -->
  <span role="status" class="shrink-0">
    {#if notice}
      <a
        href={resolve(projectHref('/settings/system'))}
        class="chip shrink-0 gap-1.5 {notice.level === 'down'
          ? 'chip-danger'
          : 'chip-warn'}"
        title={notice.detail}
        aria-label="{notice.label}. Open system status"
        data-testid="health-notice"
      >
        <Icon name="triangle-alert" size={14} />
        <span class="hidden lg:inline">{notice.label}</span>
      </a>
    {/if}
  </span>
</header>

<!-- Outside the header on purpose: the header's backdrop blur makes it the containing block of
     any `position: fixed` descendant (MDN, "Containing block"), which pinned a dialog rendered
     inside it to the 48px bar instead of the viewport. -->
<AboutModal open={aboutOpen} onclose={() => (aboutOpen = false)} {appName} />

{#if drawerOpen}
  <Drawer label="Navigation" onclose={() => (drawerOpen = false)}>
    <div class="border-b border-line px-4 py-3" data-testid="drawer-space-switch">
      <SpaceSwitch showLabel onnavigate={() => (drawerOpen = false)} />
    </div>
    <nav aria-label="Primary (menu)" class="flex flex-col py-2" data-testid="drawer-nav">
      {#each navGroups as group (group.id)}
        {#if group.sections.length > 1}
          <p class="px-4 pt-3 pb-1 text-meta font-medium text-fg-2">
            {group.label}
          </p>
        {:else if group.id !== 'home'}
          <div class="my-1 border-t border-line" role="separator"></div>
        {/if}
        {#each group.sections as s (s.section)}
          <a
            href={resolve(projectHref(`/${s.section}`))}
            class="flex min-h-11 items-center border-l-2 px-4 py-2.5 text-body {section ===
            s.section
              ? 'border-accent bg-accent-soft text-fg-1'
              : 'border-transparent text-fg-2 hover:bg-surface-2 hover:text-fg-1'}"
            aria-current={section === s.section ? 'page' : undefined}
            onclick={() => (drawerOpen = false)}
          >
            {s.label}
          </a>
        {/each}
      {/each}
    </nav>
  </Drawer>
{/if}
