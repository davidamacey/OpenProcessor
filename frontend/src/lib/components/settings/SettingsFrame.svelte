<script lang="ts">
  /**
   * The app shell for the settings screens that are not under `/p/<slug>` (the account and the
   * administrator's pages): the same top bar as every project screen, then the one settings
   * layout. The project the bar speaks for comes from `ensureHubProject` in the layout's load.
   */
  import type { Snippet } from 'svelte';
  import { page } from '$app/state';
  import TopNav from '$components/shell/TopNav.svelte';
  import SettingsHub from '$components/settings/SettingsHub.svelte';
  import { APP_BADGE, APP_NAME } from '$lib/brand';
  import { projectsStore } from '$stores/projects.svelte';

  let { children }: { children: Snippet } = $props();
  const apiBase = $derived((page.data as { apiBase?: string }).apiBase ?? '');
</script>

<div
  class="flex h-[calc(100vh-var(--maintenance-bar-height,0px))] flex-col bg-surface-0 text-fg-1"
>
  {#if projectsStore.current}
    <TopNav {apiBase} appName={APP_NAME} appBadge={APP_BADGE} />
  {/if}
  <main class="min-h-0 flex-1 overflow-auto">
    <SettingsHub>{@render children()}</SettingsHub>
  </main>
</div>
