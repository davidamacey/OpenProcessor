<script lang="ts">
  /**
   * Tabs with a 2px accent underline on the active one. Two modes, chosen by the items:
   * - route / URL tabs: every item has an `href` (an app path, from `projectHref`; a query
   *   string such as `?tab=audit` is fine). Rendered as links in a `nav`, the active one
   *   `aria-current="page"`. The URL is the state, so reload and back work. With `replace`, a
   *   plain click on a tab replaces the history entry instead of adding one, for tabs of one page
   *   whose Back button must not step through them (a person's Photos and Faces).
   * - in-page tabs: no `href`; `value` and `onselect` drive it, with the tablist keyboard
   *   pattern (arrows, Home, End; the tab panel is the caller's).
   * Both sit in a `ScrollStrip`: the row scrolls sideways, a button shows on each side that
   * has hidden tabs, and the active tab is kept in view. Under 768px, when the tabs do not all
   * fit, the row is replaced by a select (a tab cut mid-word reads as broken, and a phone has no
   * room for a scroll cue to be seen); the strip stays in the page, inert, so it keeps being
   * measured and comes back when the room does. A count reads "Photos 8" in the select, as the
   * tab shows it beside its label (an option cannot hold a badge).
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import ScrollStrip from '$components/ScrollStrip.svelte';
  import Badge from './Badge.svelte';
  import Icon from './Icon.svelte';
  import type { IconName } from './iconRegistry';

  export interface TabItem {
    id: string;
    label: string;
    href?: string;
    icon?: IconName;
    count?: number | string;
    disabled?: boolean;
  }
  interface Props {
    items: TabItem[];
    /** The id of the active tab. */
    value: string;
    label: string;
    onselect?: (id: string) => void;
    /** A click on a link tab replaces the history entry. */
    replace?: boolean;
  }
  let { items, value, label, onselect, replace = false }: Props = $props();

  const asLinks = $derived(items.length > 0 && items.every((i) => i.href));

  let root = $state<HTMLDivElement | null>(null);
  let narrow = $state(false);
  let overflowing = $state(false);
  const asSelect = $derived(narrow && overflowing);

  $effect(() => {
    void items;
    const el = root;
    if (!el) return;
    const query = typeof matchMedia === 'function' ? matchMedia('(width < 48rem)') : null;
    const scroller = el.querySelector<HTMLElement>('[data-testid="tabs-strip"]');
    const measure = (): void => {
      narrow = query?.matches ?? false;
      overflowing = !!scroller && scroller.scrollWidth > scroller.clientWidth + 1;
    };
    measure();
    const watch =
      typeof ResizeObserver === 'function' ? new ResizeObserver(measure) : null;
    if (scroller) {
      watch?.observe(scroller);
      for (const child of Array.from(scroller.children)) watch?.observe(child);
    }
    window.addEventListener('resize', measure);
    return () => {
      watch?.disconnect();
      window.removeEventListener('resize', measure);
    };
  });

  function onpick(e: Event): void {
    const item = items.find((i) => i.id === (e.currentTarget as HTMLSelectElement).value);
    if (!item) return;
    if (item.href) void goto(resolve(item.href as '/'), { replaceState: replace });
    else onselect?.(item.id);
  }

  /** A plain click on a link tab; a modified click (a new tab, a download) keeps the browser's way. */
  function onlink(e: MouseEvent, item: TabItem): void {
    if (!replace || e.defaultPrevented) return;
    if (e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    void goto(resolve(item.href as '/'), { replaceState: true });
  }
  const BASE =
    'relative inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap border-b-2 px-3 py-2 text-control [--focus-offset:-2px] touch:min-h-11';
  const cls = (item: TabItem): string =>
    `${BASE} ${
      item.id === value
        ? 'border-accent text-fg-1'
        : 'border-transparent text-fg-2 hover:text-fg-1'
    } ${item.disabled ? 'pointer-events-none opacity-50' : ''}`;

  function onkeydown(e: KeyboardEvent): void {
    const enabled = items.filter((i) => !i.disabled);
    const at = enabled.findIndex((i) => i.id === value);
    let next = -1;
    if (e.key === 'ArrowRight') next = (at + 1) % enabled.length;
    else if (e.key === 'ArrowLeft') next = (at - 1 + enabled.length) % enabled.length;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = enabled.length - 1;
    if (next < 0) return;
    e.preventDefault();
    const host = e.currentTarget as HTMLElement;
    const id = enabled[next]!.id;
    onselect?.(id);
    queueMicrotask(() => host.querySelector<HTMLElement>(`[data-tab="${id}"]`)?.focus());
  }
</script>

{#snippet inner(item: TabItem)}
  {#if item.icon}<Icon name={item.icon} size={14} />{/if}
  {item.label}
  {#if item.count !== undefined}<Badge>{item.count}</Badge>{/if}
{/snippet}

<div class="relative mb-4 border-b border-line" data-testid="tabs" bind:this={root}>
  {#if asSelect}
    <select
      class="select mb-2 w-full"
      aria-label={label}
      {value}
      onchange={onpick}
      data-testid="tabs-select"
    >
      {#each items as item (item.id)}
        <option value={item.id} disabled={item.disabled}>
          {item.label}{item.count !== undefined ? ` ${item.count}` : ''}
        </option>
      {/each}
    </select>
  {/if}
  <div
    class={asSelect ? 'invisible absolute inset-x-0 top-0 h-0 overflow-hidden' : ''}
    inert={asSelect}
  >
    {#if asLinks}
      <ScrollStrip navLabel={label} activeKey={value} testId="tabs-strip">
        {#each items as item (item.id)}
          <a
            class={cls(item)}
            href={resolve(item.href as '/')}
            data-tab={item.id}
            aria-current={item.id === value ? 'page' : undefined}
            aria-disabled={item.disabled || undefined}
            onclick={(e) => onlink(e, item)}
          >
            {@render inner(item)}
          </a>
        {/each}
      </ScrollStrip>
    {:else}
      <ScrollStrip activeKey={value} testId="tabs-strip">
        <div
          class="flex min-w-max"
          role="tablist"
          aria-label={label}
          {onkeydown}
          tabindex="-1"
        >
          {#each items as item (item.id)}
            <button
              type="button"
              role="tab"
              class={cls(item)}
              data-tab={item.id}
              data-active={item.id === value ? 'true' : undefined}
              aria-selected={item.id === value}
              tabindex={item.id === value ? 0 : -1}
              disabled={item.disabled}
              onclick={() => onselect?.(item.id)}
            >
              {@render inner(item)}
            </button>
          {/each}
        </div>
      </ScrollStrip>
    {/if}
  </div>
</div>
