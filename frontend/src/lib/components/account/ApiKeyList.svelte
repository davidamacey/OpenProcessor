<script lang="ts">
  /**
   * The person's API keys: name, the start of the key, what it may do, the library it is limited
   * to, when it was last used and when it ends. Create (a fresh proof first; the secret is shown
   * once) and revoke.
   */
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import Section from '$components/ui/Section.svelte';
  import {
    createApiKey,
    listApiKeys,
    revokeApiKey,
    type ApiKeyCreate,
    type ApiKeyCreated as ApiKeyCreatedView,
    type ApiKeyPage,
    type ApiKeyView,
  } from '$lib/api_account';
  import { formatInstant } from '$lib/format/date';
  import { accountAct } from './accountAct';
  import ApiKeyCreateDialog from './ApiKeyCreateDialog.svelte';
  import ApiKeyCreated from './ApiKeyCreated.svelte';
  import PagedFrame from './PagedFrame.svelte';
  import { PagedList } from './pagedList.svelte';

  const list = new PagedList<ApiKeyView, ApiKeyPage>(listApiKeys, (page) => page.keys);
  let creating = $state(false);
  let created = $state<ApiKeyCreatedView | null>(null);
  let revoking = $state<ApiKeyView | null>(null);
  let busy = $state(false);

  onMount(() => {
    void list.load();
    return () => list.dispose();
  });

  // The words of a scope are the page's served options; a scope the person may no longer give
  // is shown by its id.
  const scopeLabel = (scope: string): string =>
    list.first?.scope_options.find((o) => o.scope === scope)?.label ?? scope;

  const columns: Column<ApiKeyView>[] = [
    { id: 'name', label: 'Name', value: (k) => k.name },
    { id: 'prefix', label: 'Key starts', value: (k) => k.prefix },
    { id: 'scopes', label: 'Permissions' },
    { id: 'library', label: 'Library', value: (k) => k.project_name ?? '' },
    { id: 'used', label: 'Last used', value: (k) => k.last_used_at ?? '' },
    { id: 'expires', label: 'Ends', value: (k) => k.expires_at ?? '' },
    { id: 'acts', label: 'Actions', acts: true },
  ];

  async function create(body: ApiKeyCreate): Promise<void> {
    busy = true;
    const done = await accountAct(() => createApiKey(body), 'API key created');
    busy = false;
    if (!done) return;
    creating = false;
    created = done.value;
    await list.load();
  }

  async function revoke(): Promise<void> {
    const target = revoking;
    if (!target) return;
    revoking = null;
    busy = true;
    const done = await accountAct(() => revokeApiKey(target.key_id), 'API key revoked');
    busy = false;
    if (done) await list.load();
  }
</script>

<Section
  title="API keys"
  description="Keys let a script or another program act as you, with only the permissions you choose."
>
  {#snippet actions()}
    <Button
      variant="primary"
      icon="plus"
      disabled={list.status !== 'ready'}
      onclick={() => (creating = true)}
      data-testid="api-key-new"
    >
      Create a key
    </Button>
  {/snippet}
  <PagedFrame
    {list}
    noun="API keys"
    emptyTitle="No API keys yet"
    emptyDescription="Create a key to let a script use your library."
    emptyIcon="lock"
  >
    <DataTable
      {columns}
      rows={list.items}
      rowKey={(k) => k.key_id}
      rowTestId={(k) => `api-key-${k.key_id}`}
      label="API keys"
    >
      {#snippet cell(row, col)}
        {#if col.id === 'name'}
          {row.name}
        {:else if col.id === 'prefix'}
          <code>{row.prefix}</code>
        {:else if col.id === 'scopes'}
          {row.scopes.map(scopeLabel).join(', ')}
        {:else if col.id === 'library'}
          {row.project_name ?? 'All my libraries'}
        {:else if col.id === 'used'}
          {formatInstant(row.last_used_at)}
        {:else if col.id === 'expires'}
          {row.expires_at ? formatInstant(row.expires_at) : 'Never'}
        {:else}
          <Button
            size="sm"
            aria-label="Revoke {row.name}"
            onclick={() => (revoking = row)}
            data-testid="api-key-revoke"
          >
            Revoke
          </Button>
        {/if}
      {/snippet}
    </DataTable>
  </PagedFrame>
</Section>

{#if creating && list.first}
  <ApiKeyCreateDialog
    options={list.first}
    {busy}
    onsubmit={(b) => void create(b)}
    oncancel={() => (creating = false)}
  />
{/if}

{#if created}
  <ApiKeyCreated {created} onclose={() => (created = null)} />
{/if}

{#if revoking}
  <ConfirmDialog
    title="Revoke API key"
    confirmLabel="Revoke key"
    danger
    {busy}
    onconfirm={() => void revoke()}
    oncancel={() => (revoking = null)}
  >
    <p>
      Anything using {revoking.name} stops working at once. A revoked key cannot be restored.
    </p>
  </ConfirmDialog>
{/if}
