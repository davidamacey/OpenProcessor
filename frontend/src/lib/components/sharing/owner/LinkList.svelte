<script lang="ts">
  /**
   * A table of links: what each one shows, its state, when it stops, when it was last opened and
   * what guests added. Rotating and revoking ask once; a rotated link's new address is shown
   * once, as for a new link. The rows come in the served order (newest first).
   */
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Modal from '$components/Modal.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
  import type { ShareLink, ShareLinkCreated } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { undoLibraryOperation } from '$lib/api_library';
  import { UNDO_TTL_MS } from '$lib/library/libraryActs';
  import { removeLinkUploads, revokeLink, rotateLink } from '$lib/api_sharing';
  import { formatBytes } from '$lib/format/bytes';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { toastStore } from '$stores/toast.svelte';
  import LinkCreated from './LinkCreated.svelte';

  interface Props {
    links: ShareLink[];
    /** A link changed: read the list again. */
    onchanged: () => void;
    label: string;
  }
  let { links, onchanged, label }: Props = $props();

  type Pending = { act: 'rotate' | 'revoke' | 'uploads'; link: ShareLink };
  let pending = $state<Pending | null>(null);
  let created = $state<ShareLinkCreated | null>(null);
  let busy = $state(false);

  const columns: Column<ShareLink>[] = [
    { id: 'link', label: 'Link' },
    { id: 'state', label: 'State' },
    { id: 'expires', label: 'Stops working' },
    { id: 'opened', label: 'Last opened' },
    { id: 'uploads', label: 'Added by guests', numeric: true },
    { id: 'acts', label: 'Actions', acts: true },
  ];

  const nameOf = (l: ShareLink): string =>
    l.title ?? l.album_title ?? 'Link to chosen photos';
  const stateTone = (l: ShareLink) =>
    l.state === 'active' ? 'success' : l.state === 'expired' ? 'warn' : 'danger';
  const stateText = (l: ShareLink): string =>
    l.state.charAt(0).toUpperCase() + l.state.slice(1);

  function items(l: ShareLink): MenuItem[] {
    const live = l.state === 'active';
    return [
      {
        id: 'rotate',
        label: 'Make a new address',
        icon: 'refresh-cw',
        disabled: !live,
        onselect: () => (pending = { act: 'rotate', link: l }),
      },
      {
        id: 'uploads',
        label: "Remove this link's uploads",
        icon: 'upload',
        disabled: l.uploaded_files === 0,
        onselect: () => (pending = { act: 'uploads', link: l }),
      },
      {
        id: 'revoke',
        label: 'Stop this link',
        icon: 'trash',
        tone: 'danger',
        disabled: l.state === 'revoked',
        onselect: () => (pending = { act: 'revoke', link: l }),
      },
    ];
  }

  async function undo(opId: string): Promise<void> {
    try {
      await undoLibraryOperation(opId);
      toastStore.success('Undone');
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
    onchanged();
  }

  async function confirm(): Promise<void> {
    if (!pending || busy) return;
    const { act, link } = pending;
    busy = true;
    try {
      if (act === 'rotate') {
        created = await rotateLink(link.link_id);
      } else if (act === 'revoke') {
        await revokeLink(link.link_id);
        toastStore.success(`${nameOf(link)} stopped. Nobody can open it now.`);
      } else {
        const op = await removeLinkUploads(link.link_id);
        toastStore.push({
          kind: 'success',
          text: `Removing ${plural(link.uploaded_files, 'photo')} guests added. They go to the trash.`,
          ttl_ms: UNDO_TTL_MS,
          ...(op.op_id
            ? { action: { label: 'Undo', run: () => void undo(op.op_id!) } }
            : {}),
        });
      }
      pending = null;
      onchanged();
    } catch (e) {
      toastStore.error(apiErrorText(e));
      pending = null;
    } finally {
      busy = false;
    }
  }
</script>

<DataTable
  {columns}
  rows={links}
  rowKey={(l) => l.link_id}
  {label}
  maxHeightClass="max-h-none"
  serverSort={{ applied: null, sortable: () => false, onSort: () => {} }}
>
  {#snippet cell(l, col)}
    {#if col.id === 'link'}
      <span class="flex min-w-0 flex-col" data-testid="link-row">
        <span class="flex items-center gap-1.5 text-body text-fg-1">
          <Icon name="link" size={14} class="shrink-0 text-fg-3" />
          <span class="truncate" title={nameOf(l)}>{nameOf(l)}</span>
          {#if l.has_password}
            <Icon
              name="lock"
              size={14}
              label="Has a password"
              class="shrink-0 text-fg-3"
            />
          {/if}
        </span>
        {#if l.slug}
          <span class="truncate text-meta text-fg-2" title={l.slug}>{l.slug}</span>
        {/if}
      </span>
    {:else if col.id === 'state'}
      <Chip tone={stateTone(l)}>{stateText(l)}</Chip>
    {:else if col.id === 'expires'}
      <span class="text-meta text-fg-2">{formatInstant(l.expires_at)}</span>
    {:else if col.id === 'opened'}
      <span class="text-meta text-fg-2">
        {l.last_opened_at ? formatInstant(l.last_opened_at) : 'Never opened'}
      </span>
    {:else if col.id === 'uploads'}
      {#if l.allow_upload}
        <span class="text-meta text-fg-2 tabular-nums" data-testid="link-uploads">
          {plural(l.uploaded_files, 'photo')}, {formatBytes(l.uploaded_bytes)}
        </span>
      {:else}
        <span class="text-meta text-fg-3">Uploads are off</span>
      {/if}
    {:else}
      <Menu
        label={`Actions for ${nameOf(l)}`}
        triggerIcon="ellipsis"
        align="end"
        triggerTestid="link-menu"
        items={items(l)}
      />
    {/if}
  {/snippet}
</DataTable>

{#if pending?.act === 'rotate'}
  <ConfirmDialog
    title="Make a new address?"
    confirmLabel="Make a new address"
    {busy}
    onconfirm={() => void confirm()}
    oncancel={() => (pending = null)}
  >
    <p class="text-body text-fg-1">
      "{nameOf(pending.link)}" gets a new address. The old address stops working at once.
    </p>
  </ConfirmDialog>
{:else if pending?.act === 'revoke'}
  <ConfirmDialog
    title="Stop this link?"
    confirmLabel="Stop the link"
    danger
    {busy}
    onconfirm={() => void confirm()}
    oncancel={() => (pending = null)}
  >
    <p class="text-body text-fg-1">
      "{nameOf(pending.link)}" stops working at once for everyone who has it. This cannot
      be undone; make a new link to share again.
    </p>
  </ConfirmDialog>
{:else if pending?.act === 'uploads'}
  <ConfirmDialog
    title="Remove what guests added?"
    confirmLabel="Remove the photos"
    danger
    {busy}
    onconfirm={() => void confirm()}
    oncancel={() => (pending = null)}
  >
    <p class="text-body text-fg-1">
      {plural(pending.link.uploaded_files, 'photo')} added through "{nameOf(
        pending.link,
      )}" go to the trash. Photos you added yourself stay.
    </p>
  </ConfirmDialog>
{/if}

{#if created}
  <Modal
    label="The new address"
    onclose={() => (created = null)}
    panelClass="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
    data-testid="link-rotated-dialog"
  >
    <h2 class="mb-3 text-title font-semibold text-fg-1">The new address</h2>
    <LinkCreated {created} ondone={() => (created = null)} />
  </Modal>
{/if}
