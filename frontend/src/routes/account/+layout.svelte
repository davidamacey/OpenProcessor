<script lang="ts">
  /** The account screen sits outside the project shell, so it carries its own main landmark. */
  import type { Snippet } from 'svelte';

  let { children }: { children: Snippet } = $props();
</script>

<main>{@render children()}</main>
