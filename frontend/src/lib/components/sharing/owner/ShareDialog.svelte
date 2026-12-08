<script lang="ts">
  /**
   * Shares an album: who it is shared with and what they may do (People), and the public links
   * to it (Link). Everything offered (roles, what visitors see, expiries, limits) and every
   * sentence (what the share leaves out) is served; a change applies at once. The dialog
   * traps focus and returns it to the Share button.
   */
  import { onMount } from 'svelte';
  import { resolve } from '$app/paths';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import Tabs from '$components/ui/Tabs.svelte';
  import type {
    AlbumShare,
    AlbumShareSettings,
    ShareChoices,
    ShareLinkCreated,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    getAlbumShare,
    getShareChoices,
    listLinks,
    putAlbumShare,
    stopSharingAlbum,
  } from '$lib/api_sharing';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { ReadState } from '$lib/sharing/readState.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import DetailsPicker from './DetailsPicker.svelte';
  import PlateTextSwitch from './PlateTextSwitch.svelte';
  import GrantList from './GrantList.svelte';
  import LinkCreated from './LinkCreated.svelte';
  import LinkForm from './LinkForm.svelte';
  import LinkList from './LinkList.svelte';

  interface Props {
    albumId: string;
    albumTitle: string;
    onclose: () => void;
  }
  let { albumId, albumTitle, onclose }: Props = $props();
  const choices = new ReadState<ShareChoices>((s) => getShareChoices(s));
  const share = new ReadState<AlbumShare>((s) => getAlbumShare(albumId, s));
  const links = new ReadState((s) =>
    listLinks({ shareId: share.data?.share_id ?? null }, s),
  );

  let tab = $state<'people' | 'link'>('people');
  let making = $state(false);
  let created = $state<ShareLinkCreated | null>(null);
  let stopping = $state(false);
  let busy = $state(false);
  let error = $state<string | null>(null);

  onMount(() => {
    void choices.load();
    void share.load();
    return () => {
      choices.dispose();
      share.dispose();
      links.dispose();
    };
  });

  // The links belong to the share: read them once its id is known, and again when it changes.
  const shareId = $derived(share.data?.share_id ?? null);
  $effect(() => {
    if (shareId === null) return;
    void links.load(true);
  });

  const ready = $derived(choices.status === 'ready' && share.status === 'ready');
  const failed = $derived(choices.status === 'failed' || share.status === 'failed');

  async function save(settings: AlbumShareSettings): Promise<void> {
    if (busy) return;
    busy = true;
    error = null;
    try {
      share.set(await putAlbumShare(albumId, settings));
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }

  async function stop(): Promise<void> {
    busy = true;
    try {
      await stopSharingAlbum(albumId);
      toastStore.success(`"${albumTitle}" is no longer shared. Its links stopped.`);
      onclose();
    } catch (e) {
      toastStore.error(apiErrorText(e));
      stopping = false;
    } finally {
      busy = false;
    }
  }

  function madeLink(c: ShareLinkCreated): void {
    making = false;
    created = c;
    void share.load(true);
    void links.load(true);
  }
</script>

<Modal
  label="Share this album"
  {onclose}
  panelClass="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
  data-testid="share-dialog"
>
  <div class="mb-3 flex items-start justify-between gap-3">
    <div class="min-w-0">
      <h2 class="text-title font-semibold text-fg-1">Share this album</h2>
      <p class="truncate text-meta text-fg-2" title={albumTitle}>{albumTitle}</p>
    </div>
    <Button
      icon="x"
      variant="ghost"
      aria-label="Close"
      data-testid="share-close"
      onclick={onclose}
    />
  </div>

  {#if failed}
    <ErrorState
      title="The sharing settings did not load"
      error={choices.error ?? share.error}
      onretry={() => {
        void choices.load();
        void share.load();
      }}
    />
  {:else if !ready || !choices.data || !share.data}
    <div data-testid="share-loading"><Skeleton lines={5} /></div>
  {:else}
    {@const c = choices.data}
    {@const s = share.data}
    <Tabs
      label="Share with people or by link"
      value={tab}
      items={[
        { id: 'people', label: 'People', icon: 'people', count: s.grants.length },
        { id: 'link', label: 'Link', icon: 'link', count: links.data?.links.length },
      ]}
      onselect={(id) => (tab = id as 'people' | 'link')}
    />

    {#if tab === 'people'}
      <div class="flex flex-col gap-5" data-testid="share-people">
        <GrantList
          {albumId}
          share={s}
          roles={c.roles}
          onchange={(next) => share.set(next)}
        />

        <Section title="What they can see and do">
          <div class="flex flex-col gap-4">
            <DetailsPicker
              choices={c.details}
              value={s.settings.details}
              onchange={(v) => void save({ ...s.settings, details: v })}
            />
            <label class="flex items-start gap-3 text-body text-fg-1 touch:min-h-11">
              <input
                type="checkbox"
                class="mt-1"
                checked={s.settings.allow_download}
                disabled={busy}
                data-testid="share-download"
                onchange={(e) =>
                  void save({ ...s.settings, allow_download: e.currentTarget.checked })}
              />
              <span>
                They can download
                <span class="block text-meta text-fg-2">
                  Single photos and the whole album as a zip.
                </span>
              </span>
            </label>
            <PlateTextSwitch
              checked={s.settings.include_plate_text}
              disabled={busy}
              testid="share-plate-text"
              onchange={(on) => void save({ ...s.settings, include_plate_text: on })}
            />
            <label class="flex items-start gap-3 text-body text-fg-1 touch:min-h-11">
              <input
                type="checkbox"
                class="mt-1"
                checked={s.settings.comments_enabled}
                disabled={busy}
                data-testid="share-comments"
                onchange={(e) =>
                  void save({ ...s.settings, comments_enabled: e.currentTarget.checked })}
              />
              <span>
                Comments and likes
                <span class="block text-meta text-fg-2">
                  People with access can comment on the album and on single photos.
                </span>
              </span>
            </label>
          </div>
        </Section>

        {#if s.not_shared.total > 0 || s.not_shared.unknown}
          <p
            class="flex items-start gap-2 rounded-control border border-line bg-surface-2 p-3 text-meta text-fg-1"
            data-testid="not-shared"
          >
            <Icon name="info" size={16} class="mt-0.5 shrink-0 text-fg-3" />
            <span>
              {s.not_shared.sentence}
              <a
                class="link-meta"
                href={resolve(libraryHref('/library/exclusions') as '/')}
                data-testid="not-shared-rules"
              >
                See your rules
              </a>
            </span>
          </p>
        {/if}

        {#if s.shared}
          <div class="flex justify-start">
            <Button
              variant="danger"
              icon="trash"
              class="touch:min-h-11"
              data-testid="share-stop"
              onclick={() => (stopping = true)}
            >
              Stop sharing this album
            </Button>
          </div>
        {/if}
      </div>
    {:else}
      <div class="flex flex-col gap-4" data-testid="share-link">
        {#if created}
          <LinkCreated {created} ondone={() => (created = null)} />
        {:else if making}
          <LinkForm
            choices={c}
            {albumId}
            oncreated={madeLink}
            oncancel={() => (making = false)}
          />
        {:else}
          <div class="flex justify-end">
            <Button
              variant="primary"
              icon="link"
              class="touch:min-h-11"
              data-testid="make-link"
              onclick={() => (making = true)}
            >
              Make a link
            </Button>
          </div>
          {#if links.status === 'failed'}
            <ErrorState
              title="The links did not load"
              error={links.error}
              onretry={() => void links.load()}
            />
          {:else if links.status === 'loading' && shareId !== null}
            <Skeleton lines={3} />
          {:else if !links.data || links.data.links.length === 0 || shareId === null}
            <EmptyState
              icon="link"
              title="No links to this album yet"
              description="A link lets anyone who has it see the album, without an account. You choose when it stops and whether it asks for a password."
            />
          {:else}
            <LinkList
              label="Links to this album"
              links={links.data.links}
              onchanged={() => void links.load(true)}
            />
          {/if}
        {/if}
      </div>
    {/if}

    {#if error}
      <p class="mt-3 text-body text-danger-text" role="alert" data-testid="share-error">
        {error}
      </p>
    {/if}
  {/if}
</Modal>

{#if stopping}
  <ConfirmDialog
    title="Stop sharing this album?"
    confirmLabel="Stop sharing"
    danger
    {busy}
    onconfirm={() => void stop()}
    oncancel={() => (stopping = false)}
  >
    <p class="text-body text-fg-1">
      "{albumTitle}" disappears for everyone it is shared with, and its links stop
      working. The photos stay in your library.
    </p>
  </ConfirmDialog>
{/if}
