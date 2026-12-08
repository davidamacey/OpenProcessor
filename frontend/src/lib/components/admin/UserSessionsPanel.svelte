<script lang="ts">
  /**
   * Where one person is signed in, for the administrator: device, how, when and from where, and
   * a button that ends every session of theirs (after a fresh proof). The words are the served
   * ones of the person's own session list.
   */
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import PagedFrame from '$components/account/PagedFrame.svelte';
  import { PagedList } from '$components/account/pagedList.svelte';
  import { accountAct } from '$components/account/accountAct';
  import Button from '$components/ui/Button.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import type { SessionPage, SessionView } from '$lib/api_account';
  import { listUserSessions, revokeUserSessions } from '$lib/api_admin';
  import { formatInstant } from '$lib/format/date';

  interface Props {
    userId: string;
    name: string;
  }
  let { userId, name }: Props = $props();

  const list = new PagedList<SessionView, SessionPage>(
    (cursor, signal) => listUserSessions(userId, cursor, signal),
    (page) => page.sessions,
  );
  let asking = $state(false);
  let busy = $state(false);

  onMount(() => {
    void list.load();
    return () => list.dispose();
  });

  const columns: Column<SessionView>[] = [
    { id: 'device', label: 'Device', value: (s) => s.device },
    { id: 'method', label: 'Signed in with', value: (s) => s.auth_method_label },
    { id: 'seen', label: 'Last active', value: (s) => s.last_seen_at },
    { id: 'state', label: 'State', value: (s) => s.state_label },
  ];

  async function endAll(): Promise<void> {
    asking = false;
    busy = true;
    const done = await accountAct(() => revokeUserSessions(userId), `${name} signed out`);
    busy = false;
    if (done) await list.load();
  }
</script>

<section aria-labelledby="user-sessions-title" data-testid="user-sessions">
  <div class="mb-2 flex flex-wrap items-center justify-between gap-2">
    <h3 id="user-sessions-title" class="text-control font-semibold text-fg-1">
      Sessions
    </h3>
    <Button
      size="sm"
      variant="danger"
      loading={busy}
      disabled={list.items.length === 0}
      disabledReason="There are no sessions to end"
      onclick={() => (asking = true)}
      data-testid="user-sessions-end"
    >
      Sign out everywhere
    </Button>
  </div>
  <PagedFrame
    {list}
    noun="sessions"
    emptyTitle="Not signed in"
    emptyDescription="This user has no sessions."
    emptyIcon="lock"
  >
    <DataTable
      {columns}
      rows={list.items}
      rowKey={(s) => s.session_id}
      rowTestId={(s) => `user-session-${s.session_id}`}
      label="Sessions of {name}"
      stack
    >
      {#snippet cell(row, col)}
        {#if col.id === 'device'}
          {row.device}
        {:else if col.id === 'method'}
          {row.auth_method_label}
        {:else if col.id === 'seen'}
          {formatInstant(row.last_seen_at)}
        {:else}
          {row.state_label}
        {/if}
      {/snippet}
    </DataTable>
  </PagedFrame>
</section>

{#if asking}
  <ConfirmDialog
    title="Sign {name} out everywhere"
    confirmLabel="Sign out everywhere"
    danger
    {busy}
    onconfirm={() => void endAll()}
    oncancel={() => (asking = false)}
  >
    <p>Every session of {name} ends at once. They can sign in again.</p>
  </ConfirmDialog>
{/if}
