<script lang="ts">
  /**
   * The person's passkeys: add one (a fresh proof first, then the browser's own prompt), rename,
   * remove. The address a passkey belongs to is served, because a passkey made on one address
   * does not exist on another. The last way to sign in cannot be removed: the server refuses
   * and its sentence is shown.
   */
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import Section from '$components/ui/Section.svelte';
  import {
    deletePasskey,
    listPasskeys,
    passkeyRegisterOptions,
    patchPasskey,
    registerPasskey,
    type PasskeyPage,
    type PasskeyView,
  } from '$lib/api_account';
  import { apiErrorText } from '$lib/api_errors';
  import { formatInstant } from '$lib/format/date';
  import { toastStore } from '$stores/toast.svelte';
  import { accountAct } from './accountAct';
  import PagedFrame from './PagedFrame.svelte';
  import { PagedList } from './pagedList.svelte';
  import { CeremonyCancelled, passkeysSupported, register } from './passkeyCeremony';
  import TextPromptDialog from './TextPromptDialog.svelte';

  const list = new PagedList<PasskeyView, PasskeyPage>(listPasskeys);
  let renaming = $state<PasskeyView | null>(null);
  let removing = $state<PasskeyView | null>(null);
  let busy = $state(false);
  let adding = $state(false);

  onMount(() => {
    void list.load();
    return () => list.dispose();
  });

  const columns: Column<PasskeyView>[] = [
    { id: 'name', label: 'Name', value: (p) => p.name },
    { id: 'rp', label: 'Works on', value: (p) => p.rp_id },
    { id: 'added', label: 'Added', value: (p) => p.created_at },
    { id: 'used', label: 'Last used', value: (p) => p.last_used_at ?? '' },
    { id: 'acts', label: 'Actions', acts: true },
  ];

  async function add(): Promise<void> {
    adding = true;
    try {
      const done = await accountAct(async () => {
        const served = await passkeyRegisterOptions();
        let credential: Record<string, unknown>;
        try {
          credential = await register(served);
        } catch (e) {
          if (e instanceof CeremonyCancelled) throw e;
          throw new Error(list.first?.failure_message ?? 'The passkey was not added.', {
            cause: e,
          });
        }
        return registerPasskey({ flow_id: served.flow_id, credential });
      }, 'Passkey added');
      if (done) await list.load();
    } finally {
      adding = false;
    }
  }

  async function rename(name: string): Promise<void> {
    const target = renaming;
    if (!target) return;
    busy = true;
    try {
      await patchPasskey(target.id, { name });
      toastStore.success('Passkey renamed');
      renaming = null;
      await list.load();
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
    }
  }

  async function remove(): Promise<void> {
    const target = removing;
    if (!target) return;
    removing = null;
    busy = true;
    const done = await accountAct(() => deletePasskey(target.id), 'Passkey removed');
    busy = false;
    if (done) await list.load();
  }
</script>

<Section
  title="Passkeys"
  description="Sign in with your fingerprint, face, screen lock or a security key."
>
  {#snippet actions()}
    <Button
      variant="primary"
      icon="plus"
      loading={adding}
      disabled={!passkeysSupported() || list.status !== 'ready'}
      disabledReason={passkeysSupported()
        ? undefined
        : (list.first?.failure_message ?? undefined)}
      onclick={() => void add()}
      data-testid="passkey-add"
    >
      Add a passkey
    </Button>
  {/snippet}
  <PagedFrame
    {list}
    emptyTitle="No passkeys yet"
    emptyDescription="A passkey signs you in without typing a password."
    emptyIcon="lock"
  >
    <DataTable
      {columns}
      rows={list.items}
      rowKey={(p) => p.id}
      rowTestId={(p) => `passkey-${p.id}`}
      label="Passkeys"
    >
      {#snippet cell(row, col)}
        {#if col.id === 'name'}
          {row.name}
        {:else if col.id === 'rp'}
          <code>{row.rp_id}</code>
        {:else if col.id === 'added'}
          {formatInstant(row.created_at)}
        {:else if col.id === 'used'}
          {formatInstant(row.last_used_at)}
        {:else}
          <div class="flex gap-1">
            <Button
              size="sm"
              icon="pencil"
              aria-label="Rename {row.name}"
              onclick={() => (renaming = row)}
            />
            <Button
              size="sm"
              icon="trash"
              aria-label="Remove {row.name}"
              onclick={() => (removing = row)}
            />
          </div>
        {/if}
      {/snippet}
    </DataTable>
  </PagedFrame>
</Section>

{#if renaming}
  <TextPromptDialog
    title="Rename passkey"
    label="Name"
    initial={renaming.name}
    confirmLabel="Rename"
    {busy}
    onsubmit={(v) => void rename(v)}
    oncancel={() => (renaming = null)}
  />
{/if}

{#if removing}
  <ConfirmDialog
    title="Remove passkey"
    confirmLabel="Remove passkey"
    danger
    {busy}
    onconfirm={() => void remove()}
    oncancel={() => (removing = null)}
  >
    <p>
      {removing.name} will no longer sign you in. You can add it again later.
    </p>
  </ConfirmDialog>
{/if}
