<script lang="ts">
  /**
   * Project settings sit in the one settings layout (`SettingsHub`), shared with the account and the
   * administrator's pages, so the sections, the search, the close control and the mobile list are the
   * same on every settings screen.
   *
   * Docs read: SvelteKit routing, nested layouts (svelte.dev/docs/kit/routing#layout).
   */
  import type { Snippet } from 'svelte';
  import SettingsHub from '$components/settings/SettingsHub.svelte';

  let { children }: { children: Snippet } = $props();
</script>

<SettingsHub>{@render children()}</SettingsHub>
