<script lang="ts">
  /**
   * The one page heading: the h1 (20px, semibold, on every page), an optional description,
   * chips next to the title (`meta`) and the page's actions on the right. A page has one
   * primary action; it goes in `actions`. While the count line is still being read,
   * `describing` draws a bar where it will be, and `titleLoading` one for a title that is
   * not known yet (the h1 then reads `title` to assistive tech only), so the page below does
   * not move. A page one level below a list has `back`: one link above the title that names
   * where it goes ("Settings", "Region profiles"), the same on every such page. A click does what
   * the browser's Back does when the app has a page before this one (`$lib/navigation/historyBack`),
   * so the query, filters and scroll of the page before return; a direct visit goes to `href`.
   */
  import type { Snippet } from 'svelte';
  import { resolve } from '$app/paths';
  import { backClick } from '$lib/navigation/historyBack';
  import Icon from './Icon.svelte';

  interface Props {
    title: string;
    description?: string;
    describing?: boolean;
    /** Bars the description skeleton draws on a narrow screen, where the line wraps. */
    describingLines?: number;
    titleLoading?: boolean;
    /** The page this one hangs under: its name, and its path (already through `projectHref`). */
    back?: { label: string; href: string };
    meta?: Snippet;
    actions?: Snippet;
  }
  let {
    title,
    description,
    describing = false,
    describingLines = 1,
    titleLoading = false,
    back,
    meta,
    actions,
  }: Props = $props();
</script>

<header class="mb-4 flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
  <div class="min-w-0">
    {#if back}
      <a
        class="link-meta mb-1 gap-1"
        href={resolve(back.href as '/')}
        aria-label="Back to {back.label}"
        onclick={backClick}
        data-testid="page-back"
      >
        <Icon name="arrow-left" size={14} />{back.label}
      </a>
    {/if}
    <div class="flex flex-wrap items-center gap-2">
      {#if titleLoading}
        <h1 class="sr-only">{title}</h1>
        <span
          class="inline-block h-6 w-40 animate-pulse rounded-chip bg-surface-2"
          aria-hidden="true"
          data-testid="title-skeleton"
        ></span>
      {:else}
        <h1 class="text-h1 font-semibold text-fg-1">{title}</h1>
      {/if}
      {@render meta?.()}
    </div>
    {#if description}
      <p class="mt-0.5 max-w-prose text-body text-pretty text-fg-2">{description}</p>
    {:else if describing}
      <div
        class="mt-0.5 animate-pulse text-body"
        aria-hidden="true"
        data-testid="description-skeleton"
      >
        {#each Array.from({ length: describingLines }, (_, n) => n) as n (n)}
          <p class={n > 0 ? 'md:hidden' : ''}>
            <span
              class="inline-block h-3.5 w-96 max-w-full rounded-chip bg-surface-2 align-middle"
            ></span>
          </p>
        {/each}
      </div>
    {/if}
  </div>
  {#if actions}
    <div class="flex flex-wrap items-center gap-2">{@render actions()}</div>
  {/if}
</header>
