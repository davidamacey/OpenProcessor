<script lang="ts">
  /**
   * Partners: people who see this whole library, read only (except what the owner archives,
   * hides or keeps out). Each has a details choice and a downloads switch of their own; a
   * partner is added by picking a person, and revoked after one question.
   */
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    PartnerEdit,
    PartnerShare,
    PartnerShares,
    ShareChoices,
    UserPick,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    addPartner,
    editPartner,
    getShareChoices,
    listPartners,
    revokePartner,
  } from '$lib/api_sharing';
  import { formatDay } from '$lib/format/date';
  import { ReadState } from '$lib/sharing/readState.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import DetailsPicker from './DetailsPicker.svelte';
  import PlateTextSwitch from './PlateTextSwitch.svelte';
  import GranteePicker from './GranteePicker.svelte';

  const partners = new ReadState<PartnerShares>((s) => listPartners(s));
  const choices = new ReadState<ShareChoices>((s) => getShareChoices(s));

  let adding = $state(false);
  let picked = $state<UserPick | null>(null);
  let details = $state('');
  let allowDownload = $state(true);
  let includePlateText = $state(false);
  let revoking = $state<PartnerShare | null>(null);
  let busy = $state(false);
  let error = $state<string | null>(null);

  onMount(() => {
    void partners.load();
    void choices.load();
    return () => {
      partners.dispose();
      choices.dispose();
    };
  });

  function startAdding(): void {
    const first = choices.data?.details;
    details =
      first?.find((d) => d.default && d.allowed)?.value ??
      first?.find((d) => d.allowed)?.value ??
      '';
    picked = null;
    allowDownload = true;
    includePlateText = false;
    error = null;
    adding = true;
  }

  async function add(): Promise<void> {
    if (!picked || busy) return;
    busy = true;
    error = null;
    try {
      await addPartner({
        user_id: picked.user_id,
        details,
        allow_download: allowDownload,
        include_plate_text: includePlateText,
      });
      toastStore.success(`${picked.display_name} can now see this library`);
      adding = false;
      await partners.load(true);
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }

  async function change(p: PartnerShare, patch: Partial<PartnerEdit>): Promise<void> {
    if (busy) return;
    busy = true;
    try {
      await editPartner(p.partner_id, patch);
      await partners.load(true);
    } catch (e) {
      toastStore.error(apiErrorText(e));
      await partners.load(true);
    } finally {
      busy = false;
    }
  }

  async function revoke(): Promise<void> {
    if (!revoking || busy) return;
    const gone = revoking;
    busy = true;
    try {
      await revokePartner(gone.partner_id);
      toastStore.success(`${gone.display_name} no longer sees this library`);
      revoking = null;
      await partners.load(true);
    } catch (e) {
      toastStore.error(apiErrorText(e));
      revoking = null;
    } finally {
      busy = false;
    }
  }
</script>

<Section
  title="Partners"
  description="A partner sees all of this library except what you archive, hide or keep out. They cannot change anything."
>
  {#snippet actions()}
    {#if !adding && partners.status === 'ready'}
      <Button icon="user-plus" data-testid="partner-add" onclick={startAdding}>
        Add a partner
      </Button>
    {/if}
  {/snippet}

  <div class="flex flex-col gap-4" data-testid="partners-page">
    {#if adding && choices.data}
      <div
        class="flex flex-col gap-4 rounded-card border border-line p-4"
        data-testid="partner-form"
      >
        {#if picked}
          <p
            class="flex items-center gap-2 text-body text-fg-1"
            data-testid="partner-picked"
          >
            <Icon name="person" size={16} class="text-fg-3" />
            {picked.display_name}
            <Button size="sm" variant="ghost" onclick={() => (picked = null)}>
              Change
            </Button>
          </p>
        {:else}
          <GranteePicker withGroups={false} {busy} onpickuser={(p) => (picked = p)} />
        {/if}
        <DetailsPicker
          choices={choices.data.details}
          value={details}
          onchange={(v) => (details = v)}
        />
        <label class="flex items-start gap-3 text-body text-fg-1 touch:min-h-11">
          <input
            type="checkbox"
            class="mt-1"
            bind:checked={allowDownload}
            data-testid="partner-download"
          />
          <span>
            Can download
            <span class="block text-meta text-fg-2">
              Single photos and zips of their photos.
            </span>
          </span>
        </label>
        <PlateTextSwitch
          checked={includePlateText}
          testid="partner-plate-text"
          onchange={(on) => (includePlateText = on)}
        />
        {#if error}
          <p class="text-body text-danger-text" role="alert" data-testid="partner-error">
            {error}
          </p>
        {/if}
        <div class="flex flex-wrap justify-end gap-2">
          <Button class="touch:min-h-11" disabled={busy} onclick={() => (adding = false)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            icon="user-plus"
            class="touch:min-h-11"
            loading={busy}
            disabled={!picked || details === ''}
            disabledReason={!picked ? 'Pick a person first' : undefined}
            data-testid="partner-save"
            onclick={() => void add()}
          >
            Add partner
          </Button>
        </div>
      </div>
    {/if}

    {#if partners.status === 'loading' || choices.status === 'loading'}
      <div data-testid="partners-loading"><Skeleton lines={3} /></div>
    {:else if partners.status === 'failed' || choices.status === 'failed' || !partners.data || !choices.data}
      <ErrorState
        title="The partners did not load"
        error={partners.error ?? choices.error}
        onretry={() => {
          void partners.load();
          void choices.load();
        }}
      />
    {:else if partners.data.partners.length === 0}
      {#if !adding}
        <EmptyState
          icon="people"
          title="No partners yet"
          description="Add someone you trust, such as your partner, to let them browse your whole library."
        />
      {/if}
    {:else}
      {@const c = choices.data}
      <ul class="flex flex-col divide-y divide-line" aria-label="Partners">
        {#each partners.data.partners as p (p.partner_id)}
          <li
            class="flex flex-wrap items-center gap-x-4 gap-y-2 py-3"
            data-testid="partner-row"
          >
            <span class="min-w-0 basis-full sm:flex-1 sm:basis-0">
              <span class="block truncate text-body text-fg-1" title={p.display_name}>
                {p.display_name}
              </span>
              <span class="block text-meta text-fg-3">
                Since {formatDay(p.created_at)}
              </span>
            </span>
            <label class="flex flex-col gap-1">
              <span class="text-meta text-fg-2" data-testid="partner-details-label">
                What {p.display_name} sees about each photo
              </span>
              <select
                class="select"
                value={p.details}
                disabled={busy}
                data-testid="partner-details"
                onchange={(e) => void change(p, { details: e.currentTarget.value })}
              >
                {#each c.details as d (d.value)}
                  <option
                    value={d.value}
                    disabled={!d.allowed}
                    title={d.reason ?? undefined}
                  >
                    {d.label}
                  </option>
                {/each}
              </select>
            </label>
            <label class="flex items-center gap-2 text-body text-fg-1 touch:min-h-11">
              <input
                type="checkbox"
                checked={p.allow_download}
                disabled={busy}
                data-testid="partner-downloads"
                onchange={(e) =>
                  void change(p, { allow_download: e.currentTarget.checked })}
              />
              Can download
            </label>
            <PlateTextSwitch
              compact
              checked={p.include_plate_text}
              disabled={busy}
              testid="partner-plate-texts"
              onchange={(on) => void change(p, { include_plate_text: on })}
            />
            <Button
              icon="x"
              variant="ghost"
              aria-label={`Stop sharing with ${p.display_name}`}
              disabled={busy}
              data-testid="partner-revoke"
              onclick={() => (revoking = p)}
            />
          </li>
        {/each}
      </ul>
    {/if}
  </div>
</Section>

{#if revoking}
  <ConfirmDialog
    title="Stop sharing the library?"
    confirmLabel="Stop sharing"
    danger
    {busy}
    onconfirm={() => void revoke()}
    oncancel={() => (revoking = null)}
  >
    <p class="text-body text-fg-1">
      {revoking.display_name} will no longer see any photo of this library. You can add them
      again later.
    </p>
  </ConfirmDialog>
{/if}
