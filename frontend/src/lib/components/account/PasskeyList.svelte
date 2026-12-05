<script lang="ts">
  /**
   * The person's passkeys: add one (a fresh proof first, then the browser's own prompt), rename,
   * remove. Whether a passkey can be made at all, the reason when it cannot, and the words for a
   * prompt the browser could not finish are the served passkey offer of `GET /auth/status`. The
   * last way to sign in cannot be removed: the server refuses and its sentence is shown. The help on
   * synced passkeys is the served `sync_help` of the first page.
   */
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import Section from '$components/ui/Section.svelte';
  import {
    deletePasskey,
    getAuthStatus,
    listPasskeys,
    passkeyRegisterOptions,
    patchPasskey,
    registerPasskey,
    type AuthMethodOffer,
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

  const list = new PagedList<PasskeyView, PasskeyPage>(
    listPasskeys,
    (page) => page.passkeys,
  );
  let offer = $state<AuthMethodOffer | null>(null);
  let renaming = $state<PasskeyView | null>(null);
  let removing = $state<PasskeyView | null>(null);
  let busy = $state(false);
  let adding = $state(false);

  onMount(() => {
    const controller = new AbortController();
    void list.load();
    getAuthStatus(controller.signal).then(
      (s) => (offer = s.methods.find((m) => m.method === 'passkey') ?? null),
      () => undefined,
    );
    return () => {
      controller.abort();
      list.dispose();
    };
  });

  const canAdd = $derived(passkeysSupported() && (offer?.offered ?? true));

  const columns: Column<PasskeyView>[] = [
    { id: 'name', label: 'Name', value: (p) => p.name },
    { id: 'synced', label: 'Kept', value: (p) => p.synced_label ?? '' },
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
          throw offer?.failure_message
            ? new Error(offer.failure_message, { cause: e })
            : e;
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
      await patchPasskey(target.passkey_id, { name });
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
    const done = await accountAct(
      () => deletePasskey(target.passkey_id),
      'Passkey removed',
    );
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
      disabled={!canAdd || list.status !== 'ready'}
      disabledReason={canAdd
        ? undefined
        : (offer?.reason ?? offer?.failure_message ?? undefined)}
      onclick={() => void add()}
      data-testid="passkey-add"
    >
      Add a passkey
    </Button>
  {/snippet}
  <PagedFrame
    {list}
    noun="passkeys"
    emptyTitle="No passkeys yet"
    emptyDescription="A passkey signs you in without typing a password."
    emptyIcon="lock"
  >
    <DataTable
      {columns}
      rows={list.items}
      rowKey={(p) => p.passkey_id}
      rowTestId={(p) => `passkey-${p.passkey_id}`}
      label="Passkeys"
    >
      {#snippet cell(row, col)}
        {#if col.id === 'name'}
          {row.name}
        {:else if col.id === 'synced'}
          {row.synced_label ?? '—'}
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
  {#if list.first}
    <p class="mt-3 text-meta text-fg-2" data-testid="passkey-sync-help">
      {list.first.sync_help}
    </p>
  {/if}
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
