<script lang="ts">
  /**
   * The server's audit log, newest first, keyset-paged by the served cursor. The filters are the
   * served kinds, the people of the server and a range of days; each change reads the first page
   * again. Every row's words (kind, summary, result) are the server's.
   */
  import { onMount } from 'svelte';
  import AuditRows from '$components/account/AuditRows.svelte';
  import PagedFrame from '$components/account/PagedFrame.svelte';
  import { PagedList } from '$components/account/pagedList.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { AuditEventView, AuditPage } from '$lib/api_account';
  import { shownOfTotal } from '$lib/format/count';
  import { listAdminUsers, listAudit, type AdminUserView } from '$lib/api_admin';

  let kind = $state('');
  let person = $state('');
  let from = $state('');
  let to = $state('');
  let people = $state<AdminUserView[]>([]);
  const id = $props.id();

  /** A picked day as the instant its local day starts, in UTC (`to` is the start of the next day). */
  function dayStart(day: string, plusDays = 0): string | null {
    if (!day) return null;
    const [y, m, d] = day.split('-').map(Number);
    return new Date(y, m - 1, d + plusDays).toISOString();
  }

  const list = new PagedList<AuditEventView, AuditPage>(
    (cursor, signal) =>
      listAudit(
        {
          kind: kind || null,
          user_id: person || null,
          from: dayStart(from),
          to: dayStart(to, 1),
        },
        cursor,
        signal,
      ),
    (page) => page.events,
  );

  $effect(() => {
    void [kind, person, from, to];
    void list.load();
  });
  onMount(() => {
    const controller = new AbortController();
    listAdminUsers(null, controller.signal).then(
      (p) => (people = p.users),
      () => undefined,
    );
    return () => {
      controller.abort();
      list.dispose();
    };
  });

  const kinds = $derived(list.first?.kind_options ?? []);
  const total = $derived(list.first?.total ?? null);
  const filtered = $derived(kind !== '' || person !== '' || from !== '' || to !== '');
  function reset(): void {
    kind = person = from = to = '';
  }
</script>

<form
  class="mb-4 flex flex-wrap items-end gap-3"
  aria-label="Filter the audit log"
  onsubmit={(e) => e.preventDefault()}
  data-testid="audit-filters"
>
  <div>
    <label class="mb-1 block text-control text-fg-1" for="au-kind-{id}">Event</label>
    <select id="au-kind-{id}" class="select" bind:value={kind} data-testid="audit-kind">
      <option value="">All events</option>
      {#each kinds as k (k.value)}
        <option value={k.value}>{k.label}</option>
      {/each}
    </select>
  </div>
  <div>
    <label class="mb-1 block text-control text-fg-1" for="au-person-{id}">Person</label>
    <select
      id="au-person-{id}"
      class="select"
      bind:value={person}
      data-testid="audit-person"
    >
      <option value="">Everyone</option>
      {#each people as p (p.user_id)}
        <option value={p.user_id}>{p.display_name}</option>
      {/each}
    </select>
  </div>
  <div>
    <label class="mb-1 block text-control text-fg-1" for="au-from-{id}">From</label>
    <input
      id="au-from-{id}"
      class="input"
      type="date"
      bind:value={from}
      data-testid="audit-from"
    />
  </div>
  <div>
    <label class="mb-1 block text-control text-fg-1" for="au-to-{id}">To</label>
    <input
      id="au-to-{id}"
      class="input"
      type="date"
      bind:value={to}
      data-testid="audit-to"
    />
  </div>
  {#if filtered}
    <Button icon="x" onclick={reset} data-testid="audit-clear">Clear filters</Button>
  {/if}
</form>

<PagedFrame
  {list}
  noun="events"
  emptyIcon="audit"
  emptyTitle={filtered ? 'No events match' : 'No events yet'}
  emptyDescription={filtered
    ? 'Nothing in the log matches those filters.'
    : 'Sign-ins and changes to people are listed here as they happen.'}
>
  {#if total !== null}
    <p class="mb-2 text-meta text-fg-2 tabular-nums" data-testid="audit-count">
      {shownOfTotal(list.items.length, total, list.first?.total_capped ?? false, false)} events
    </p>
  {/if}
  <AuditRows rows={list.items} label="Audit log" testIdPrefix="audit" byPerson />
</PagedFrame>
