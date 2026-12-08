<script lang="ts">
  /**
   * A grouped vertical nav (the Settings sections): group headings, links with an optional
   * icon and count, the current one marked by an accent bar and `aria-current`. Below 768px
   * (`collapseBelow="lg"`: 1024px, for a page whose content needs the width a tablet has) it
   * collapses to a select under a visible label (`selectLabel`, else `label`), so a long list
   * never takes the screen. `href`s are app paths from `projectHref`.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import Badge from './Badge.svelte';
  import Icon from './Icon.svelte';
  import type { IconName } from './iconRegistry';

  export interface SidebarItem {
    id: string;
    label: string;
    href: string;
    icon?: IconName;
    count?: number | string;
  }
  export interface SidebarGroup {
    heading: string;
    /** Set on a group the person can collapse (see `collapsible`); the key `onToggle` reports. */
    id?: string;
    items: SidebarItem[];
  }
  interface Props {
    groups: SidebarGroup[];
    current: string;
    label: string;
    /** The visible label above the select below md; defaults to `label`. */
    selectLabel?: string;
    /** The width from which the list is a sidebar; below it, the select. */
    collapseBelow?: 'md' | 'lg';
    /** The label sits left of the select on one row (a 44px row, not a label above a select): for
     *  a page whose first screen belongs to its content, such as a photo grid. */
    inlineLabel?: boolean;
    /** Ids of the groups shown collapsed. A group is collapsible when it has an `id` and
     *  `onToggle` is given; the group holding the current page never collapses. */
    collapsed?: readonly string[];
    onToggle?: (id: string, open: boolean) => void;
  }
  let {
    groups,
    current,
    label,
    selectLabel,
    collapseBelow = 'md',
    inlineLabel = false,
    collapsed = [],
    onToggle,
  }: Props = $props();
  // Whole class names, so Tailwind sees them.
  const SELECT_HIDDEN = { md: 'md:hidden', lg: 'lg:hidden' } as const;
  const NAV_SHOWN = { md: 'md:flex', lg: 'lg:flex' } as const;
  const selectId = $props.id();

  const isOpen = (g: SidebarGroup): boolean =>
    !g.id ||
    !onToggle ||
    !collapsed.includes(g.id) ||
    g.items.some((i) => i.id === current);

  function onchange(e: Event): void {
    const item = groups
      .flatMap((g) => g.items)
      .find((i) => i.id === (e.target as HTMLSelectElement).value);
    if (item) void goto(resolve(item.href as '/'));
  }
</script>

<div
  class={inlineLabel
    ? `flex items-center gap-2 ${SELECT_HIDDEN[collapseBelow]}`
    : 'contents'}
>
  <label
    for={selectId}
    class="text-meta font-medium text-fg-2 {inlineLabel
      ? 'shrink-0'
      : `mb-1 block ${SELECT_HIDDEN[collapseBelow]}`}"
  >
    {selectLabel ?? label}
  </label>
  <select
    id={selectId}
    class="select w-full {SELECT_HIDDEN[collapseBelow]} {inlineLabel
      ? 'min-w-0 flex-1'
      : ''}"
    value={current}
    {onchange}
    data-testid="sidebar-select"
  >
    {#each groups as g (g.heading)}
      <optgroup label={g.heading}>
        {#each g.items as item (item.id)}
          <option value={item.id}>{item.label}</option>
        {/each}
      </optgroup>
    {/each}
  </select>
</div>

<nav
  class="hidden flex-col gap-4 {NAV_SHOWN[collapseBelow]}"
  aria-label={label}
  data-testid="sidebar-nav"
>
  {#each groups as g (g.heading)}
    {@const open = isOpen(g)}
    <div>
      {#if g.id && onToggle}
        <button
          type="button"
          class="mb-1 flex min-h-6 w-full items-center gap-1 px-3 text-left text-meta font-medium text-fg-2 hover:text-fg-1 touch:min-h-11"
          aria-expanded={open}
          data-testid="sidebar-group-toggle"
          onclick={() => onToggle(g.id!, !open)}
        >
          <Icon name={open ? 'chevron-down' : 'chevron-right'} size={14} />
          {g.heading}
        </button>
      {:else}
        <p class="mb-1 px-3 text-meta font-medium text-fg-2">
          {g.heading}
        </p>
      {/if}
      {#if open}
        {#each g.items as item (item.id)}
          <a
            href={resolve(item.href as '/')}
            aria-current={item.id === current ? 'page' : undefined}
            class="flex items-center gap-2 rounded-control border-l-2 px-3 py-1.5 text-control touch:min-h-11 {item.id ===
            current
              ? 'border-accent bg-accent-soft text-fg-1'
              : 'border-transparent text-fg-2 hover:bg-surface-2 hover:text-fg-1'}"
          >
            {#if item.icon}<Icon name={item.icon} size={14} />{/if}
            <span class="min-w-0 flex-1 truncate">{item.label}</span>
            {#if item.count !== undefined}<Badge>{item.count}</Badge>{/if}
          </a>
        {/each}
      {/if}
    </div>
  {/each}
</nav>
