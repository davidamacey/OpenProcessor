<script lang="ts">
  /**
   * The full-size view of one shared photo, over the shared `Modal` (scrim, focus trap, Escape,
   * focus return). The picture is the served preview; beside it are the details the share's
   * choice serves (`SharedPhotoDetail`: date, place, camera, lens, exposure, file name, and
   * people's names only when served), a download when the served flags allow one, and what the
   * caller puts in `side` (the activity of this photo). The arrows step to the next photo; a
   * photo's removal is offered only when the served `can_remove` says so.
   */
  import type { Snippet } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { SharedPhoto, SharedPhotoDetail } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import SharedPicture from './../SharedPicture.svelte';
  import SharedVideo from './../SharedVideo.svelte';
  import { formatInstant } from '$lib/format/date';
  import { photoLabel } from '$lib/sharing/recipient';

  interface Props {
    photos: readonly SharedPhoto[];
    index: number;
    load: (imageId: string, signal: AbortSignal) => Promise<SharedPhotoDetail>;
    onclose: () => void;
    onindex: (index: number) => void;
    /** Offered only for a photo whose served `can_remove` is true. */
    onremove?: (photo: SharedPhoto) => void;
    /** The activity of the photo, drawn beside the details; gets the served detail. */
    side?: Snippet<[SharedPhotoDetail]>;
    /** A partner's library serves no people; its viewer never shows them. */
    showPeople?: boolean;
  }
  let {
    photos,
    index,
    load,
    onclose,
    onindex,
    onremove,
    side,
    showPeople = true,
  }: Props = $props();

  const photo = $derived(photos[index]);
  let detail = $state.raw<SharedPhotoDetail | null>(null);
  let failure = $state<unknown>(null);
  let attempt = $state(0);

  $effect(() => {
    void attempt;
    const current = photo;
    if (!current) return;
    const controller = new AbortController();
    detail = null;
    failure = null;
    load(current.image_id, controller.signal).then(
      (d) => {
        if (!controller.signal.aborted) detail = d;
      },
      (e: unknown) => {
        if (!controller.signal.aborted) failure = e;
      },
    );
    return () => controller.abort();
  });

  function onkeydown(e: KeyboardEvent): void {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const target = e.target;
    if (target instanceof HTMLElement && target.closest('input, textarea, select'))
      return;
    if (e.key === 'ArrowLeft' && index > 0) onindex(index - 1);
    else if (e.key === 'ArrowRight' && index < photos.length - 1) onindex(index + 1);
    else return;
    e.preventDefault();
  }

  const facts = $derived(
    detail
      ? (
          [
            ['Taken', detail.taken ? formatInstant(detail.taken) : null],
            ['Place', detail.place],
            [
              'Position',
              detail.position
                ? detail.position.map((n) => n.toFixed(2)).join(', ')
                : null,
            ],
            ['Camera', detail.camera],
            ['Lens', detail.lens],
            ['Exposure', detail.exposure],
            ['File', detail.file_name],
            ['Added by', detail.added_by?.name ?? null],
            [
              'People',
              showPeople && detail.people.length > 0
                ? detail.people.map((p) => p.name).join(', ')
                : null,
            ],
          ] as [string, string | null][]
        ).filter(([, v]) => v !== null && v !== '')
      : [],
  );
</script>

<svelte:window {onkeydown} />
<Modal
  label="Photo"
  {onclose}
  scrim="bg-black/95"
  panelClass="flex h-full w-full max-w-[96vw] flex-col"
  data-testid="shared-viewer"
>
  <div class="flex shrink-0 items-center gap-2 pb-2 text-fg-1">
    <span
      class="min-w-0 flex-1 truncate text-title font-semibold"
      title={photo ? photoLabel(photo) : undefined}
    >
      {photo ? photoLabel(photo) : 'Photo'}
    </span>
    <Button
      variant="ghost"
      size="sm"
      icon="chevron-left"
      aria-label="Previous photo"
      disabled={index <= 0}
      onclick={() => onindex(index - 1)}
      data-testid="viewer-prev"
    />
    <Button
      variant="ghost"
      size="sm"
      icon="chevron-right"
      aria-label="Next photo"
      disabled={index >= photos.length - 1}
      onclick={() => onindex(index + 1)}
      data-testid="viewer-next"
    />
    <Button
      variant="ghost"
      size="sm"
      icon="x"
      aria-label="Close"
      onclick={onclose}
      data-testid="viewer-close"
    />
  </div>
  {#if photo}
    <div class="flex min-h-0 flex-1 flex-col gap-3 md:flex-row">
      <div class="flex min-h-0 flex-1 items-center justify-center">
        {#if photo.media_kind === 'video' && photo.playback_url}
          <SharedVideo
            playbackUrl={photo.playback_url}
            downloadUrl={photo.download_url}
            label={photoLabel(photo)}
          />
        {:else}
          <SharedPicture
            src={photo.preview_url}
            pending={photo.picture_pending}
            alt={photoLabel(photo)}
            class="max-h-full max-w-full object-contain"
            data-testid="viewer-picture"
          />
        {/if}
      </div>
      <aside
        class="flex max-h-[45%] min-h-0 shrink-0 flex-col gap-3 overflow-y-auto rounded-card border border-line bg-surface-1 p-4 text-fg-1 md:max-h-full md:w-80"
        aria-label="Photo details"
        data-testid="viewer-side"
      >
        {#if failure}
          <ErrorState
            title="The details did not load"
            error={failure}
            onretry={() => attempt++}
          />
        {:else if !detail}
          <Skeleton lines={4} />
        {:else}
          <dl
            class="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-body"
            data-testid="viewer-facts"
          >
            {#each facts as [name, value] (name)}
              <dt class="text-fg-2">{name}</dt>
              <dd class="min-w-0 break-words text-fg-1">{value}</dd>
            {/each}
          </dl>
          <div class="flex flex-wrap gap-2">
            <!-- eslint-disable svelte/no-navigation-without-resolve -- the picture files are served by the API, not SvelteKit routes -->
            {#if photo.media_kind !== 'video' && detail.can_download && detail.download_url}
              <a
                class="btn btn-sm"
                href={resolveApiUrl(detail.download_url)}
                download
                data-testid="viewer-download"
              >
                <Icon name="download" size={14} />Download
              </a>
            {/if}
            {#if photo.media_kind !== 'video'}
              <a
                class="btn btn-sm"
                href={resolveApiUrl(detail.full_url)}
                target="_blank"
                rel="noopener noreferrer"
                data-testid="viewer-full"
              >
                <Icon name="external-link" size={14} />Full size
              </a>
            {/if}
            <!-- eslint-enable svelte/no-navigation-without-resolve -->
            {#if onremove && photo.can_remove}
              <Button
                size="sm"
                variant="danger"
                icon="trash"
                onclick={() => onremove(photo)}
                data-testid="viewer-remove"
              >
                Remove from album
              </Button>
            {/if}
          </div>
          {@render side?.(detail)}
        {/if}
      </aside>
    </div>
  {/if}
</Modal>
