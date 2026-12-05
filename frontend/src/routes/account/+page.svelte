<script lang="ts">
  /**
   * The person's own account in one place: profile, sign-in (password, passkeys), sessions,
   * API keys, the locked-folder PIN and recent activity. The tab is in the address
   * (`?tab=sessions`), so reload and Back work. Every word, option and refusal is served.
   */
  import { page } from '$app/state';
  import ActivityTab from '$components/account/ActivityTab.svelte';
  import ApiKeyList from '$components/account/ApiKeyList.svelte';
  import LockedFolderTab from '$components/account/LockedFolderTab.svelte';
  import ProfileTab from '$components/account/ProfileTab.svelte';
  import SessionList from '$components/account/SessionList.svelte';
  import SignInTab from '$components/account/SignInTab.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import Tabs, { type TabItem } from '$components/ui/Tabs.svelte';
  import { getAccount, type AccountView } from '$lib/api_account';
  import { backTo } from '$lib/projectPaths';

  const TABS: TabItem[] = [
    { id: 'profile', label: 'Profile', href: '/account' },
    { id: 'sign-in', label: 'Sign-in', href: '/account?tab=sign-in' },
    { id: 'sessions', label: 'Sessions', href: '/account?tab=sessions' },
    { id: 'api-keys', label: 'API keys', href: '/account?tab=api-keys' },
    { id: 'locked-folder', label: 'Locked folder', href: '/account?tab=locked-folder' },
    { id: 'activity', label: 'Activity', href: '/account?tab=activity' },
  ];

  const tab = $derived(
    TABS.find((t) => t.id === page.url.searchParams.get('tab'))?.id ?? 'profile',
  );

  let account = $state<AccountView | null>(null);
  let failure = $state<unknown>(null);
  let attempt = $state(0);

  $effect(() => {
    void attempt;
    const controller = new AbortController();
    failure = null;
    getAccount(controller.signal).then(
      (a) => (account = a),
      (e: unknown) => {
        if (!controller.signal.aborted) failure = e;
      },
    );
    return () => controller.abort();
  });
</script>

<PageShell>
  <PageHeader
    title="Account"
    description="Your profile, how you sign in, and where you are signed in."
    back={backTo('/')}
  />
  <Tabs items={TABS} value={tab} label="Account sections" />
  <div class="mt-4" data-testid="account-body">
    {#if failure}
      <ErrorState error={failure} onretry={() => attempt++} />
    {:else if !account}
      <Skeleton lines={5} />
    {:else if tab === 'profile'}
      <ProfileTab {account} onsaved={(v) => (account = v)} />
    {:else if tab === 'sign-in'}
      <SignInTab {account} />
    {:else if tab === 'sessions'}
      <SessionList />
    {:else if tab === 'api-keys'}
      <ApiKeyList />
    {:else if tab === 'locked-folder'}
      <LockedFolderTab {account} onsaved={(v) => (account = v)} />
    {:else}
      <ActivityTab />
    {/if}
  </div>
</PageShell>
