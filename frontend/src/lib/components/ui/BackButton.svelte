<script lang="ts">
  /**
   * The one way back: a chevron and the name of the page it goes to ("Albums", "People", "Search
   * results"), a secondary `.btn-sm` (44 px on a touch screen, from app.css), at the top left of
   * the page above the h1. `PageHeader`'s `back` draws it; a page without a PageHeader (the photo
   * viewer's top bar, a view inside the workspace) uses it directly. The words come from
   * `backTo()` in `$lib/projectPaths`, never typed on a page.
   *
   * With `href` it is a link: a click does what the browser's Back does when the app has a page
   * before this one (`$lib/navigation/historyBack`), so the list returns with its query, filters
   * and scroll (`GridReturn`, `SearchReturn`); a direct visit (a shared link, a new tab) goes to
   * `href`. With `exact` the link always goes to `href` (the settings area's close control, whose
   * address is the page the person came from, recorded when they entered; the browser's Back would
   * step through the area's own tabs). With `onback` and no `href` it is a button, for a view inside a page (a cluster, a
   * cell) or a close that has work of its own (the photo viewer). `shortcut` is the key that does
   * the same, shown in the tooltip (it comes from the keymap, `keymapStore.glyph`).
   */
  import { resolve } from '$app/paths';
  import { backClick } from '$lib/navigation/historyBack';
  import Icon from './Icon.svelte';

  interface Props {
    label: string;
    href?: string;
    onback?: () => void;
    exact?: boolean;
    shortcut?: string;
    class?: string;
    'data-testid'?: string;
  }
  let {
    label,
    href,
    onback,
    exact = false,
    shortcut,
    class: className = '',
    'data-testid': testid = 'page-back',
  }: Props = $props();

  const tooltip = $derived(
    shortcut ? `Back to ${label} (${shortcut})` : `Back to ${label}`,
  );
  const CLASS = $derived(`btn-sm max-w-full shrink-0 ${className}`);
</script>

{#snippet face()}
  <Icon name="chevron-left" size={14} class="shrink-0" />
  <span class="truncate">{label}</span>
{/snippet}

{#if href}
  <a
    class={CLASS}
    href={resolve(href as '/')}
    aria-label="Back to {label}"
    title={tooltip}
    onclick={exact ? undefined : backClick}
    data-testid={testid}
  >
    {@render face()}
  </a>
{:else}
  <button
    type="button"
    class={CLASS}
    aria-label="Back to {label}"
    title={tooltip}
    onclick={onback}
    data-testid={testid}
  >
    {@render face()}
  </button>
{/if}
