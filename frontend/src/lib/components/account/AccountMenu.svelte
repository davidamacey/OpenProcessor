<script lang="ts">
  /**
   * The person's menu in the top bar: who is signed in (name and the served role label), a link
   * to the account page, the albums shared with the person, the administrator's pages when the served session says administrator,
   * About (opens the About dialog the top bar owns) and Sign out. Shown only when the root load found a
   * session.
   */
  import { page } from '$app/state';
  import Menu from '$components/ui/Menu.svelte';
  import { signOut } from './signOut';
  import type { SessionInfo } from '$lib/api_account';

  interface Props {
    onabout: () => void;
  }
  let { onabout }: Props = $props();

  const session = $derived(
    ((page.data as { session?: SessionInfo | null } | undefined)?.session ??
      null) as SessionInfo | null,
  );
  // The served session says what the person is; the administrator's pages are for `admin` only.
  const isAdmin = $derived(session?.user.role === 'admin');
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
        testid: 'account-menu-account',
      },
      {
        id: 'shared',
        label: 'Shared with me',
        href: '/shared',
        icon: 'share' as const,
        testid: 'account-menu-shared',
      },
      ...(isAdmin
        ? [
            {
              id: 'users',
              label: 'Users',
              href: '/admin/users',
              icon: 'users' as const,
              testid: 'account-menu-users',
            },
            {
              id: 'audit',
              label: 'Audit log',
              href: '/admin/audit',
              icon: 'audit' as const,
              testid: 'account-menu-audit',
            },
          ]
        : []),
      {
        id: 'about',
        label: 'About',
        icon: 'info' as const,
        onselect: onabout,
        testid: 'account-menu-about',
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
