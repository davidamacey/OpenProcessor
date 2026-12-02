<script lang="ts">
  /** Stands in for `LibraryPhotoList` in a page test: renders only the buttons beside the title. */
  import type { Snippet } from 'svelte';
  let { title, actions }: { title: string; actions?: Snippet } = $props();
</script>

<h1>{title}</h1>
{@render actions?.()}
