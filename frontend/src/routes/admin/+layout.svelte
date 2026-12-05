<script lang="ts">
  /** The administrator's screens sit outside the project shell, so they carry their own main landmark. */
  import type { Snippet } from 'svelte';

  let { children }: { children: Snippet } = $props();
</script>

<main>{@render children()}</main>
