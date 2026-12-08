<script lang="ts">
  /** Stands in for `LibraryPhotoList` in a page test: renders only the back link above the title
   *  and the buttons beside it. */
  import { resolve } from '$app/paths';
  import type { Snippet } from 'svelte';
  let {
    title,
    back,
    actions,
  }: { title: string; back?: { label: string; href: string }; actions?: Snippet } =
    $props();
</script>

{#if back}<a href={resolve(back.href as '/')} data-testid="page-back">
    {back.label}
  </a>{/if}
<h1>{title}</h1>
{@render actions?.()}
