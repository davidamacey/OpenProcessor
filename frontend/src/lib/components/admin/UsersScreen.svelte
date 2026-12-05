<script lang="ts">
  /**
   * The server's people: the list, adding a person (the setup link comes back once), editing,
   * disabling, deleting with the cancel window, and a new setup link. Every act asks for a fresh
   * proof first when the server wants one. The roles and states offered are the served ones.
   */
  import { onMount } from 'svelte';
  import { accountAct } from '$components/account/accountAct';
  import PagedFrame from '$components/account/PagedFrame.svelte';
  import { PagedList } from '$components/account/pagedList.svelte';
  import Button from '$components/ui/Button.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import {
    createAdminUser,
    deleteAdminUser,
    issueSetupLink,
    listAdminUsers,
    patchAdminUser,
    restoreAdminUser,
    type AdminUserCreate,
    type AdminUserCreated,
    type AdminUserPage,
    type AdminUserView,
    type SetupLinkAnswer,
  } from '$lib/api_admin';
  import SetupLinkShown from './SetupLinkShown.svelte';
  import UserCreateDialog from './UserCreateDialog.svelte';
  import UserDeleteDialog from './UserDeleteDialog.svelte';
  import UserEditDrawer from './UserEditDrawer.svelte';
  import UserTable from './UserTable.svelte';
  import { backTo } from '$lib/projectPaths';

  const list = new PagedList<AdminUserView, AdminUserPage>(
    listAdminUsers,
    (page) => page.users,
  );
  let creating = $state(false);
  let editing = $state<AdminUserView | null>(null);
  let deleting = $state<AdminUserView | null>(null);
  /** The link just made, for the dialog that shows it once; cleared when that dialog closes. */
  let link = $state<{
    person: string;
    answer: SetupLinkAnswer | AdminUserCreated;
  } | null>(null);
  let busy = $state(false);

  onMount(() => {
    void list.load();
    return () => list.dispose();
  });

  const roles = $derived(list.first?.role_options ?? []);
  const states = $derived(list.first?.state_options ?? []);

  async function create(body: AdminUserCreate): Promise<void> {
    busy = true;
    const done = await accountAct(() => createAdminUser(body), 'User added');
    busy = false;
    if (!done) return;
    creating = false;
    link = { person: done.value.user.display_name, answer: done.value };
    await list.load();
  }

  async function newLink(user: AdminUserView): Promise<void> {
    const done = await accountAct(() => issueSetupLink(user.user_id), 'Setup link made');
    if (done) link = { person: user.display_name, answer: done.value };
  }

  async function setState(
    user: AdminUserView,
    state: 'active' | 'disabled',
  ): Promise<void> {
    const done = await accountAct(
      () => patchAdminUser(user.user_id, { state }),
      state === 'disabled'
        ? `${user.display_name} disabled`
        : `${user.display_name} enabled`,
    );
    if (done) await list.load();
  }

  async function remove(): Promise<void> {
    const target = deleting;
    if (!target) return;
    busy = true;
    const done = await accountAct(
      () => deleteAdminUser(target.user_id),
      'Deletion scheduled',
    );
    busy = false;
    if (!done) return;
    deleting = done.value;
    await list.load();
  }

  async function restore(user: AdminUserView): Promise<void> {
    busy = true;
    const done = await accountAct(
      () => restoreAdminUser(user.user_id),
      'Deletion cancelled',
    );
    busy = false;
    if (!done) return;
    deleting = null;
    await list.load();
  }
</script>

<PageShell>
  <PageHeader
    title="Users"
    description="Everyone who can sign in to this server, their space and what they may do."
    back={backTo('/')}
  >
    {#snippet actions()}
      <Button
        variant="primary"
        icon="plus"
        disabled={list.status !== 'ready'}
        onclick={() => (creating = true)}
        data-testid="user-add"
      >
        Add a user
      </Button>
    {/snippet}
  </PageHeader>
  <PagedFrame
    {list}
    noun="users"
    emptyTitle="No users yet"
    emptyDescription="Add the first user to give them a link to set up their account."
    emptyIcon="users"
  >
    <UserTable
      users={list.items}
      onedit={(u) => (editing = u)}
      onlink={(u) => void newLink(u)}
      onstate={(u, s) => void setState(u, s)}
      ondelete={(u) => (deleting = u)}
      onrestore={(u) => (deleting = u)}
    />
  </PagedFrame>
</PageShell>

{#if creating}
  <UserCreateDialog
    {roles}
    {busy}
    onsubmit={(b) => void create(b)}
    oncancel={() => (creating = false)}
  />
{/if}

{#if link && link.answer.setup_link !== null && link.answer.warning !== null}
  <SetupLinkShown
    person={link.person}
    link={link.answer.setup_link}
    expiresAt={link.answer.setup_expires_at}
    warning={link.answer.warning}
    onclose={() => (link = null)}
  />
{/if}

{#if editing}
  <UserEditDrawer
    user={editing}
    {roles}
    {states}
    onsaved={() => void list.load()}
    onlink={(u) => void newLink(u)}
    onclose={() => (editing = null)}
  />
{/if}

{#if deleting}
  <UserDeleteDialog
    user={deleting}
    {busy}
    ondelete={() => void remove()}
    oncancelDeletion={() => void restore(deleting!)}
    onclose={() => (deleting = null)}
  />
{/if}
