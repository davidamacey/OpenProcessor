<script lang="ts">
  /**
   * Root layout: only what every route shares, project-scoped or not —
   * global CSS, the toast host, the step-up dialog, the maintenance screen, the blocking error for an unreachable
   * project list, and the global `project.*` event stream. The sign-in gate is the root load
   * (`+layout.ts`); the sign-in and setup pages are public and render without a session. The app shell
   * (top bar, nav, sidebar, every project-scoped store) lives in
   * `p/[project]/+layout.svelte`; `/projects` renders its own header.
   */
  import '@fontsource-variable/inter';
  import '@fontsource-variable/jetbrains-mono';
  import '../app.css';
  import { afterNavigate, beforeNavigate } from '$app/navigation';
  import { page } from '$app/state';
  import { updated } from '$app/state';
  import { onMount, type Snippet } from 'svelte';
  import Toast from '$components/Toast.svelte';
  import ReauthDialog from '$components/account/ReauthDialog.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import NavigationProgress from '$components/shell/NavigationProgress.svelte';
  import type { SessionInfo } from '$lib/api_account';
  import MaintenanceScreen from '$lib/components/backup/MaintenanceScreen.svelte';
  import { noteNavigation } from '$lib/navigation/historyBack';
  import { screenTitle } from '$lib/navigation/screenTitle';
  import { noteHubNavigation, settleHubOrigin } from '$lib/settings/hubOrigin';
  import { subscribeGlobalEvents } from '$lib/sse';
  import { handleProjectEvent } from '$lib/projects/projectEvents';
  import { maintenance } from '$stores/maintenance.svelte';

  interface Props {
    children?: Snippet;
    data: {
      apiBase: string;
      projectsError?: string | null;
      session?: SessionInfo | null;
      signedOut?: boolean;
    };
  }
  let { children, data }: Props = $props();

  afterNavigate(({ from, to }) => {
    noteNavigation(from);
    settleHubOrigin(to?.url ?? null);
  });
  beforeNavigate(({ from, to }) => noteHubNavigation(from?.url ?? null, to?.url ?? null));

  // The page shell in app.html says "Loading" until the first load answers; the app takes over.
  onMount(() => document.getElementById('boot-splash')?.remove());

  const title = $derived(screenTitle(page.url.pathname, page.route.id));

  // The global `project.*` stream keeps the switcher's list fresh: any
  // project event (created, archived, deleted, paused, ...) re-reads the
  // served list. A pause or resume also re-reads that project's
  // `GET {prefix}/pause` (the fuller answer: who holds the pause and why),
  // so another tab's action shows here. Never opened on a blocking
  // projectsError.
  $effect(() => {
    if (data.projectsError || data.signedOut || !data.session) return;
    const sub = subscribeGlobalEvents({
      onEvent: (event) => void handleProjectEvent(event),
    });
    return () => sub.close();
  });
</script>

<svelte:head>
  <title>{title}</title>
</svelte:head>

<NavigationProgress />

{#if data.signedOut}
  <!-- The 401 already sent the page to the sign-in page; nothing of the app renders meanwhile. -->
  <div class="p-6" data-testid="signing-out"><Skeleton lines={2} /></div>
{:else if data.projectsError}
  <!-- No scoped call can succeed without a project, so a failed
       `GET {globalApi()}/projects` is a full blocking error state — never
       a half-rendered app with every scoped request throwing
       ProjectNotSelectedError. -->
  <div
    class="flex h-screen flex-col items-center justify-center gap-3 bg-surface-0 px-6 text-center text-fg-1"
    data-testid="projects-blocking-error"
  >
    <p class="text-title font-semibold">Can't reach the backend's project list</p>
    <p class="max-w-md text-body text-fg-2">{data.projectsError}</p>
    <button
      type="button"
      class="rounded border border-line-strong px-3 py-1.5 text-body hover:border-fg-3"
      onclick={() => window.location.reload()}
    >
      Retry
    </button>
  </div>
{:else}
  <!-- The maintenance screen covers the page while the server is offline; inert takes what is under it
       out of the keyboard and the reading order too. `contents` keeps the page's own layout. -->
  <div class="contents" inert={maintenance.offline}>
    {@render children?.()}
    <ReauthDialog />
    {#if updated.current}
      <div
        class="fixed right-3 bottom-3 z-80 flex items-center gap-3 rounded border border-line-strong bg-surface-1 px-3 py-2 text-body text-fg-1"
        role="status"
        data-testid="new-version-banner"
      >
        <span>A new version is available.</span>
        <button
          type="button"
          class="rounded border border-line-strong px-2 py-0.5 hover:border-fg-3"
          onclick={() => window.location.reload()}
        >
          Reload
        </button>
      </div>
    {/if}
    <Toast />
  </div>
{/if}

<!-- Outside the branch above: while the server is offline for a restore even the project list
     refuses, and the person must see the maintenance screen, not that failure. -->
<MaintenanceScreen />
