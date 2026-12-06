<script lang="ts">
  /** Outside the project shell, so the settings frame brings the top bar and the one settings layout. */
  import type { Snippet } from 'svelte';
  import SettingsFrame from '$components/settings/SettingsFrame.svelte';

  let { children }: { children: Snippet } = $props();
</script>

<SettingsFrame>{@render children()}</SettingsFrame>
