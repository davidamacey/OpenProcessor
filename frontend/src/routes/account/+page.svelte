<script lang="ts">
  /**
   * The person's own account: profile, sign-in (password, passkeys), sessions, API keys, sharing
   * email and groups, the locked-folder PIN and recent activity. The section is in the address (`?tab=sessions`) and is
   * chosen in the settings nav (`$lib/settings/hubNav`), so reload and Back work. Every word, option and refusal is served.
   */
  import { page } from '$app/state';
  import ActivityTab from '$components/account/ActivityTab.svelte';
  import ApiKeyList from '$components/account/ApiKeyList.svelte';
  import LockedFolderTab from '$components/account/LockedFolderTab.svelte';
  import ProfileTab from '$components/account/ProfileTab.svelte';
  import SessionList from '$components/account/SessionList.svelte';
  import SignInTab from '$components/account/SignInTab.svelte';
  import EmailSection from '$components/sharing/owner/EmailSection.svelte';
  import GroupsSection from '$components/sharing/owner/GroupsSection.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { getAccount, type AccountView } from '$lib/api_account';
  import { accountTabOf } from '$lib/settings/accountTabs';

  const tab = $derived(accountTabOf(page.url.searchParams.get('tab')));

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

<PageHeader
  title="Account"
  description="Your profile, how you sign in, and where you are signed in."
/>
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
  {:else if tab === 'email'}
    <EmailSection />
  {:else if tab === 'groups'}
    <GroupsSection />
  {:else if tab === 'locked-folder'}
    <LockedFolderTab {account} onsaved={(v) => (account = v)} />
  {:else}
    <ActivityTab />
  {/if}
</div>
