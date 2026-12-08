<script lang="ts">
  /**
   * Where the person is signed in: each session with its device, how it signed in, when and from
   * where; this one is marked and cannot be ended here (Sign out is in the account menu). Ending
   * another session, or all the others, needs a fresh proof.
   */
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import Section from '$components/ui/Section.svelte';
  import {
    listSessions,
    revokeOtherSessions,
    revokeSession,
    type SessionPage,
    type SessionView,
  } from '$lib/api_account';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { accountAct } from './accountAct';
  import PagedFrame from './PagedFrame.svelte';
  import { PagedList } from './pagedList.svelte';

  const list = new PagedList<SessionView, SessionPage>(
    listSessions,
    (page) => page.sessions,
  );
  let ending = $state<SessionView | null>(null);
  let endingOthers = $state(false);
  let busy = $state(false);

  onMount(() => {
    void list.load();
    return () => list.dispose();
  });

  const others = $derived(list.items.filter((s) => !s.current));

  const columns: Column<SessionView>[] = [
    { id: 'device', label: 'Device', value: (s) => s.device },
    { id: 'method', label: 'Signed in with', value: (s) => s.auth_method_label },
    { id: 'started', label: 'Signed in', value: (s) => s.created_at },
    { id: 'seen', label: 'Last active', value: (s) => s.last_seen_at },
    { id: 'ip', label: 'Address', value: (s) => s.address ?? '' },
    { id: 'acts', label: 'Actions', acts: true },
  ];

  async function endOne(): Promise<void> {
    const target = ending;
    if (!target) return;
    // The question is answered: a step-up dialog, if one is needed, opens alone.
    ending = null;
    busy = true;
    const done = await accountAct(
      () => revokeSession(target.session_id),
      'Session signed out',
    );
    busy = false;
    if (done) await list.load();
  }

  async function endOthers(): Promise<void> {
    const count = others.length;
    endingOthers = false;
    busy = true;
    const done = await accountAct(
      () => revokeOtherSessions(),
      `${plural(count, 'other session')} signed out`,
    );
    busy = false;
    if (done) await list.load();
  }
</script>

<Section title="Sessions" description="The places you are signed in right now.">
  {#snippet actions()}
    <Button
      variant="danger"
      disabled={others.length === 0}
      disabledReason="You are not signed in anywhere else"
      onclick={() => (endingOthers = true)}
      data-testid="sessions-end-others"
    >
      Sign out everywhere else
    </Button>
  {/snippet}
  <PagedFrame
    {list}
    noun="sessions"
    emptyTitle="No sessions"
    emptyDescription="Sessions you sign in on will be listed here."
  >
    <DataTable
      {columns}
      rows={list.items}
      rowKey={(s) => s.session_id}
      rowTestId={(s) => `session-${s.session_id}`}
      label="Sessions"
    >
      {#snippet cell(row, col)}
        {#if col.id === 'device'}
          <span class="inline-flex flex-wrap items-center gap-2">
            {row.device}
            {#if row.current}<Chip tone="accent">This session</Chip>{/if}
          </span>
        {:else if col.id === 'method'}
          {row.auth_method_label}
        {:else if col.id === 'started'}
          {formatInstant(row.created_at)}
        {:else if col.id === 'seen'}
          {formatInstant(row.last_seen_at)}
        {:else if col.id === 'ip'}
          {row.address ?? '—'}
        {:else if !row.current}
          <Button
            size="sm"
            aria-label="Sign out {row.device}"
            onclick={() => (ending = row)}
            data-testid="session-end"
          >
            Sign out
          </Button>
        {/if}
      {/snippet}
    </DataTable>
  </PagedFrame>
</Section>

{#if ending}
  <ConfirmDialog
    title="Sign out this session"
    confirmLabel="Sign out"
    danger
    {busy}
    onconfirm={() => void endOne()}
    oncancel={() => (ending = null)}
  >
    <p>{ending.device} will be signed out.</p>
  </ConfirmDialog>
{/if}

{#if endingOthers}
  <ConfirmDialog
    title="Sign out everywhere else"
    confirmLabel="Sign out everywhere else"
    danger
    {busy}
    onconfirm={() => void endOthers()}
    oncancel={() => (endingOthers = false)}
  >
    <p>{plural(others.length, 'other session')} will be signed out. This one stays.</p>
  </ConfirmDialog>
{/if}
