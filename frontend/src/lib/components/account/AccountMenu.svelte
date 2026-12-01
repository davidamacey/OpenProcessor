<script lang="ts">
  /**
   * The person's menu in the top bar: who is signed in (name and the served role label), a link
   * to the account page and Sign out. Shown only when the root load found a session.
   */
  import { page } from '$app/state';
  import Menu from '$components/ui/Menu.svelte';
  import { signOut } from './signOut';
  import type { SessionInfo } from '$lib/api_account';

  const session = $derived(
    ((page.data as { session?: SessionInfo | null } | undefined)?.session ??
      null) as SessionInfo | null,
  );
</script>

{#if session}
  <Menu
    label="Account: {session.user.display_name}"
    triggerIcon="person"
    triggerTestid="account-menu"
    align="end"
    triggerClass="btn-sm btn-ghost touch:min-h-11 touch:min-w-11"
    items={[
      {
        id: 'who',
        label: `${session.user.display_name} (${session.user.role_label})`,
        disabled: true,
        testid: 'account-menu-who',
      },
      {
        id: 'account',
        label: 'Account',
        href: '/account',
        icon: 'person',
        testid: 'account-menu-account',
      },
      {
        id: 'sign-out',
        label: 'Sign out',
        onselect: () => void signOut(),
        testid: 'account-menu-sign-out',
      },
    ]}
  />
{/if}
