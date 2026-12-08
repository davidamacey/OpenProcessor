<script lang="ts">
  /**
   * The person's menu in the top bar, the same items in the same order on every screen: who is
   * signed in, then the groups Account and settings (Account, Settings, Shared with me),
   * Administration (Users, Audit log; only for the served role `admin`), About (opens the About
   * dialog the top bar owns) and Sign out. A menu button with groups and separators per the WAI-ARIA
   * APG (https://www.w3.org/WAI/ARIA/apg/patterns/menu-button/). Shown only when the root load
   * found a session.
   */
  import { page } from '$app/state';
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
  import { signOut } from './signOut';
  import type { SessionInfo } from '$lib/api_account';
  import { projectHref } from '$lib/projectPaths';
  import { hubProject } from '$lib/settings/hubProject';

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
  // The settings home is the project's own page; with no project the account is the home.
  const settingsHref = $derived.by(() => {
    const project = hubProject();
    return project ? projectHref('/settings', project.slug) : '/account';
  });

  const items = $derived<MenuItem[]>([
    {
      id: 'who',
      label: `${session?.user.display_name} (${session?.user.role_label})`,
      disabled: true,
      testid: 'account-menu-who',
    },
    {
      id: 'account',
      label: 'Account',
      href: '/account',
      icon: 'person',
      group: 'Account and settings',
      testid: 'account-menu-account',
    },
    {
      id: 'settings',
      label: 'Settings',
      href: settingsHref,
      icon: 'settings',
      group: 'Account and settings',
      testid: 'account-menu-settings',
    },
    {
      id: 'shared',
      label: 'Shared with me',
      href: '/shared',
      icon: 'share',
      group: 'Account and settings',
      testid: 'account-menu-shared',
    },
    ...(isAdmin
      ? ([
          {
            id: 'users',
            label: 'Users',
            href: '/admin/users',
            icon: 'users',
            group: 'Administration',
            testid: 'account-menu-users',
          },
          {
            id: 'audit',
            label: 'Audit log',
            href: '/admin/audit',
            icon: 'audit',
            group: 'Administration',
            testid: 'account-menu-audit',
          },
        ] satisfies MenuItem[])
      : []),
    {
      id: 'about',
      label: 'About',
      icon: 'info',
      group: 'About',
      onselect: onabout,
      testid: 'account-menu-about',
    },
    {
      id: 'sign-out',
      label: 'Sign out',
      icon: 'log-out',
      group: 'Session',
      onselect: () => void signOut(),
      testid: 'account-menu-sign-out',
    },
  ]);
</script>

{#if session}
  <Menu
    label="Account: {session.user.display_name}"
    triggerIcon="person"
    triggerTestid="account-menu"
    align="end"
    triggerClass="btn-sm btn-ghost touch:min-h-11 touch:min-w-11"
    {items}
  />
{/if}
