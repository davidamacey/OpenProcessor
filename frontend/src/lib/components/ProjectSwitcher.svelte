<script lang="ts">
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import { infiniteScroll } from '$lib/actions/infiniteScroll';
  /**
   * Top-bar project switcher (review §7.3). Lists the served `selectable`
   * projects with their `display_name` and a served status badge for
   * anything that isn't `active`; picking one navigates to the same
   * section under the new slug (`switchProjectHref`, which drops ids that
   * don't carry across projects). The switch itself is the `/p/[project]`
   * layout's job — this component only navigates. Nothing is persisted.
   *
   * The list is one bounded, scrollable page the server filters as the operator types
   * (`ProjectPickerController`, `GET /projects?q=&limit=`). It follows the WAI-ARIA APG
   * combobox pattern with a listbox popup
   * (https://www.w3.org/WAI/ARIA/apg/patterns/combobox/): focus stays in the filter box,
   * Up/Down/Home/End move the highlighted option (`aria-activedescendant`), Enter picks it,
   * Escape closes.
   *
   * The "paused" chip is the ACTIVE project's served pause state: the
   * `GET {prefix}/pause` answer (`projectPauseStore`, read by the
   * `/p/[project]` layout and refreshed on a `project.paused`/`resumed`
   * event — it includes a global GPU-training claim, with its served
   * `paused_by` and `reason` in the tooltip), falling back to the served
   * summary's own `paused` until that read lands.
   *
   * The list is two groups, "Photo libraries" first and "Workspaces" after (`kindOf`, the served
   * `kind`), each a `role="group"` named by its heading inside the one listbox (APG listbox with
   * grouped options, https://www.w3.org/WAI/ARIA/apg/patterns/listbox/examples/listbox-grouped/).
   * The button names the active project's kind in a chip, so the kind reads as a word, not only
   * an icon. The top bar's space switch can open the list on one kind (`projectPickerRequest`);
   * "Show all projects" lifts that.
   *
   * The "custom keys" badge is the ACTIVE project's served keymap
   * `is_default === false` (already loaded, so it costs nothing); other
   * projects' keymaps aren't loaded, so they carry no badge.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import { kindOf } from '$lib/projects/projectKind';
  import { switchProjectHref } from '$lib/projectPaths';
  import { switchTargetHref } from '$lib/projects/spaceSwitch';
  import { keymapStore } from '$stores/keymap.svelte';
  import { projectPauseStore } from '$stores/projectPause.svelte';
  import { projectPickerRequest } from '$stores/projectPickerRequest.svelte';
  import { projectsStore } from '$stores/projects.svelte';
  import { ProjectPickerController } from '$lib/projects/projectPickerController.svelte';
  import type { ProjectKind } from '$lib/types';
  import { onDestroy, tick } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';

  /** The two groups, in list order; the words are the headings the person reads. */
  const GROUPS: ReadonlyArray<{ kind: ProjectKind; heading: string }> = [
    { kind: 'library', heading: 'Photo libraries' },
    { kind: 'workspace', heading: 'Workspaces' },
  ];
  const KIND_WORD: Record<ProjectKind, string> = {
    library: 'Library',
    workspace: 'Workspace',
  };
  const KIND_TITLE: Record<ProjectKind, string> = {
    library: 'Photo library: browse, search and organise your photos',
    workspace: 'Labelling workspace: label images and train a model',
  };

  let open = $state(false);
  let root = $state<HTMLDivElement | null>(null);

  const current = $derived(projectsStore.current);

  // The kind chip shows only below md (the space switch beside the button names the kind from
  // there up), so the button's name carries the kind for everyone else. It starts with the
  // visible text (kind, then name) so the name contains the label (WCAG 2.5.3).
  const triggerLabel = $derived(
    current
      ? `${KIND_WORD[kindOf(current)]} ${current.display_name}, switch project`
      : 'Switch project',
  );
  const picker = new ProjectPickerController();
  let filterInput = $state<HTMLInputElement | null>(null);
  onDestroy(() => picker.dispose());
  const customKeys = $derived(keymapStore.source === 'served' && !keymapStore.isDefault);
  const pauseState = $derived(
    current ? projectPauseStore.stateFor(current.slug) : undefined,
  );
  const paused = $derived(pauseState ? pauseState.paused : (current?.paused ?? false));
  /** The served cause of the pause, verbatim: who holds it and the
   *  server's own sentence for a claim-only pause. */
  const pausedTitle = $derived.by(() => {
    const base =
      "This project's pipeline is paused: workers skip it until it's resumed on the Projects page";
    if (!pauseState) return base;
    const parts = [base];
    if (pauseState.paused_by.length > 0)
      parts.push(`Paused by: ${pauseState.paused_by.join(', ')}`);
    if (pauseState.reason) parts.push(pauseState.reason);
    return parts.join('. ');
  });

  /** The shown rows keep their index in the shown list: the keyboard highlight walks that order,
   *  which is the groups' order because the list is libraries first. */
  const groups = $derived(
    GROUPS.map((g) => ({
      ...g,
      rows: picker.shown
        .map((p, i) => ({ p, i }))
        .filter(({ p }) => kindOf(p) === g.kind),
    })).filter((g) => g.rows.length > 0),
  );
  const filterHeading = $derived(GROUPS.find((g) => g.kind === picker.kind)?.heading);

  async function openMenu(kind: ProjectKind | null): Promise<void> {
    open = true;
    picker.open(kind);
    await tick();
    filterInput?.focus();
  }

  async function toggle(): Promise<void> {
    if (open) open = false;
    else await openMenu(null);
  }

  $effect(() => {
    const asked = projectPickerRequest.kind;
    if (!asked) return;
    projectPickerRequest.clear();
    void openMenu(asked);
  });

  function onFilterKeydown(e: KeyboardEvent): void {
    if (e.key === 'ArrowDown') picker.move(1);
    else if (e.key === 'ArrowUp') picker.move(-1);
    else if (e.key === 'Home') picker.home();
    else if (e.key === 'End') picker.end();
    else if (e.key === 'Enter') {
      const p = picker.highlighted;
      if (p) choose(p.slug);
    } else return;
    e.preventDefault();
    void tick().then(() =>
      root
        ?.querySelector(`#project-option-${CSS.escape(picker.highlighted?.slug ?? '')}`)
        ?.scrollIntoView?.({ block: 'nearest' }),
    );
  }

  function choose(slug: string): void {
    open = false;
    const picked =
      picker.projects.find((p) => p.slug === slug) ??
      picker.recents.find((r) => r.slug === slug);
    if (picked) picker.remember(picked);
    if (slug === current?.slug) return;
    const from = current ? kindOf(current) : null;
    const go = (to: ProjectKind | null) =>
      void goto(
        resolve(
          to
            ? switchTargetHref(page.url, from, to, slug)
            : switchProjectHref(page.url, slug),
        ),
      );
    const known = picker.kindOfSlug(slug);
    if (known) go(known);
    else
      void projectsStore.resolve(slug).then((r) => {
        go(r.kind === 'not_found' ? null : kindOf(r.project));
      });
  }

  function onWindowPointer(e: PointerEvent): void {
    if (open && root && !root.contains(e.target as Node)) open = false;
  }

  function onKeydown(e: KeyboardEvent): void {
    if (e.key === 'Escape' && open) {
      e.stopPropagation();
      open = false;
    }
  }
</script>

<svelte:window onpointerdown={onWindowPointer} />

<!-- Below sm the menu is as wide as the top bar (the nearest positioned ancestor), not hung from the
     button, which sits 100 px in and pushed the page 30 px sideways. -->
<div
  class="relative min-w-24 shrink max-sm:static md:max-lg:min-w-20"
  bind:this={root}
  data-testid="project-switcher"
>
  <button
    type="button"
    class="flex w-full max-w-[min(16rem,55vw)] min-w-0 items-center gap-1.5 rounded border border-line px-2 py-1 text-body text-fg-1 hover:border-line-strong touch:min-h-11"
    aria-haspopup="listbox"
    aria-expanded={open}
    title="Switch project"
    aria-label={triggerLabel}
    data-testid="project-switcher-trigger"
    onclick={toggle}
    onkeydown={onKeydown}
  >
    {#if current}
      <span class="shrink-0 max-sm:hidden md:hidden" data-testid="project-switcher-kind">
        <Chip
          icon={kindOf(current) === 'library' ? 'library' : 'workspace'}
          title={KIND_TITLE[kindOf(current)]}
        >
          {KIND_WORD[kindOf(current)]}
        </Chip>
      </span>
    {/if}
    <span
      class="truncate"
      title={current?.display_name}
      data-testid="project-switcher-current"
    >
      {current?.display_name ?? '—'}
    </span>
    {#if current && current.status !== 'active'}
      <span
        class="shrink-0 rounded bg-warn-soft px-1 text-caption text-warn-text"
        data-testid="project-switcher-status"
      >
        {projectsStore.statusLabel(current.status)}
      </span>
    {/if}
    {#if paused}
      <span
        class="shrink-0 rounded bg-warn-soft px-1 text-caption text-warn-text"
        title={pausedTitle}
        data-testid="project-switcher-paused"
      >
        paused
      </span>
    {/if}
    {#if customKeys}
      <span
        class="shrink-0 rounded bg-surface-2 px-1 text-caption text-fg-2"
        title="This project's keyboard shortcuts differ from the defaults"
        data-testid="project-switcher-custom-keys"
      >
        custom keys
      </span>
    {/if}
    <Icon name="chevron-down" size={14} class="text-fg-3" />
  </button>

  {#if open}
    <div
      class="absolute left-0 top-full z-60 mt-1 w-72 max-w-[calc(100vw-1rem)] rounded border max-sm:left-2 max-sm:right-2 max-sm:w-auto max-sm:max-w-none border-line-strong bg-surface-1 shadow-xl"
      role="presentation"
      data-testid="project-switcher-menu"
      onkeydown={onKeydown}
    >
      <input
        bind:this={filterInput}
        type="text"
        class="block w-full rounded-t border-b border-line-strong bg-surface-0 px-3 py-1.5 touch:min-h-11 text-body text-fg-1 placeholder:text-fg-3 focus:outline-none"
        placeholder="Find a project…"
        role="combobox"
        aria-label="Find a project"
        aria-expanded="true"
        aria-controls="project-switcher-listbox"
        aria-autocomplete="list"
        aria-activedescendant={picker.highlighted
          ? `project-option-${picker.highlighted.slug}`
          : undefined}
        autocomplete="off"
        data-testid="project-switcher-filter"
        value={picker.query}
        oninput={(e) => picker.type(e.currentTarget.value)}
        onkeydown={onFilterKeydown}
      />
      <div
        id="project-switcher-listbox"
        class="max-h-[min(18rem,50vh)] overflow-y-auto py-1"
        role="listbox"
        aria-label="Projects"
        data-testid="project-switcher-list"
      >
        {#if picker.query.trim() === '' && picker.recents.length > 0 && !picker.kind}
          <p class="px-3 pt-1 text-meta text-fg-2 font-semibold">Recent</p>
          {#each picker.recents as r (r.slug)}
            <button
              type="button"
              class="block w-full truncate px-3 py-1 text-left text-body text-fg-2 touch:min-h-11 hover:bg-surface-2"
              data-testid="project-recent-{r.slug}"
              onclick={() => choose(r.slug)}
            >
              {r.display_name}
            </button>
          {/each}
        {/if}
        {#each groups as g (g.kind)}
          <div
            role="group"
            aria-labelledby="project-group-{g.kind}-label"
            data-testid="project-group-{g.kind}"
          >
            <div
              id="project-group-{g.kind}-label"
              role="presentation"
              class="px-3 pt-2 pb-1 text-meta font-semibold text-fg-2"
            >
              {g.heading}
            </div>
            {#each g.rows as { p, i } (p.slug)}
              <div
                id="project-option-{p.slug}"
                role="option"
                tabindex="-1"
                aria-selected={i === picker.active}
                class="flex w-full cursor-pointer items-center gap-2 px-3 py-1.5 text-left text-body touch:min-h-11 {i ===
                picker.active
                  ? 'bg-surface-2'
                  : ''} {p.slug === current?.slug ? 'text-white' : 'text-fg-2'}"
                data-testid="project-option-{p.slug}"
                onclick={() => choose(p.slug)}
                onkeydown={() => {}}
              >
                <span
                  class="shrink-0"
                  title={KIND_TITLE[g.kind]}
                  data-testid="project-kind-{g.kind}-{p.slug}"
                >
                  <Icon
                    name={g.kind === 'library' ? 'library' : 'workspace'}
                    size={16}
                    class="text-fg-3"
                  />
                </span>
                <span class="min-w-0 flex-1">
                  <span class="block truncate">{p.display_name}</span>
                  <code class="block truncate text-caption text-fg-3">{p.slug}</code>
                </span>
                {#if p.status !== 'active'}
                  <span
                    class="shrink-0 rounded bg-warn-soft px-1 text-caption text-warn-text"
                  >
                    {projectsStore.statusLabel(p.status)}
                  </span>
                {/if}
                {#if p.slug === current?.slug}
                  <span class="shrink-0 text-meta text-fg-3">current</span>
                {/if}
              </div>
            {/each}
          </div>
        {:else}
          <p class="px-3 py-2 text-meta text-fg-3" role="status">
            {#if picker.error}{picker.error}{:else if picker.loading}Loading…{:else if picker.kind}No
              {filterHeading?.toLowerCase()} in what is loaded.{:else}No project matches "{picker.query}".{/if}
          </p>
        {/each}
        <!-- Inside the box that scrolls: the foot below sits outside it and would always be near. -->
        <div
          use:infiniteScroll={{
            onload: () => picker.more(),
            disabled: !picker.hasMore || picker.loading || !!picker.error,
          }}
          aria-hidden="true"
          class="h-px"
        ></div>
      </div>
      {#if picker.kind}
        <div class="border-t border-line px-2 py-1">
          <Button
            size="sm"
            variant="ghost"
            class="w-full justify-start touch:min-h-11"
            title="Show photo libraries and workspaces together"
            data-testid="project-switcher-show-all"
            onclick={() => picker.showAll()}
          >
            Show all projects
          </Button>
        </div>
      {/if}
      {#if picker.projects.length > 0}
        <div
          class="flex items-center gap-2 px-3 py-1 text-caption text-fg-3"
          data-testid="project-switcher-more"
        >
          {#if picker.hasMore}
            <InfiniteFooter
              compact
              shown={picker.projects.length}
              total={picker.total}
              capped={false}
              unknown={false}
              noun="projects"
              loading={picker.loading}
              error={picker.error}
              testid="project-switcher-more-button"
              sentinel={false}
              onmore={() => picker.more()}
            />
          {:else}
            <span>Showing {picker.projects.length} of {picker.total}</span>
          {/if}
        </div>
      {/if}
      <div class="my-1 border-t border-line"></div>
      <a
        href={resolve('/projects')}
        class="block px-3 py-1.5 text-body text-fg-2 hover:bg-surface-2 hover:text-white"
        data-testid="project-switcher-manage"
        onclick={() => (open = false)}
      >
        Manage projects…
      </a>
    </div>
  {/if}
</div>
