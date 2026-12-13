<script lang="ts">
  /**
   * One photo of a link, large: the served preview, the served details (only what the link's
   * choice lets through; a field that is not served is not drawn), previous and next, and
   * Download when the answer says it is allowed. Every picture address and every word comes from
   * the server; the position is text, never a map, so the page makes no request outside the
   * app's own address.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { SharedPhoto, SharedPhotoDetail } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import SharedPicture from '../SharedPicture.svelte';
  import SharedVideo from '../SharedVideo.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { getLinkPhoto } from '$lib/api_sharing';
  import { formatInstant } from '$lib/format/date';

  interface Props {
    linkId: string;
    photos: readonly SharedPhoto[];
    index: number;
    onindex: (index: number) => void;
    onclose: () => void;
  }
  let { linkId, photos, index, onindex, onclose }: Props = $props();

  const photo = $derived(photos[index]);
  let detail = $state.raw<SharedPhotoDetail | null>(null);
  let failed = $state<string | null>(null);
  // The details sit beside the photo on a wide screen and are one press away on a phone.
  let panel = $state(
    typeof matchMedia === 'function' && matchMedia('(min-width: 48rem)').matches,
  );

  $effect(() => {
    const id = photo?.image_id;
    if (!id) return;
    const controller = new AbortController();
    detail = null;
    failed = null;
    getLinkPhoto(linkId, id, controller.signal).then(
      (d) => (detail = d),
      (e: unknown) => {
        if (!controller.signal.aborted) failed = apiErrorText(e);
      },
    );
    return () => controller.abort();
  });

  const rows = $derived.by(() => {
    const d = detail;
    if (!d) return [];
    const position = d.position ? `${d.position[0]}, ${d.position[1]}` : null;
    const people = d.people.length ? d.people.map((p) => p.name).join(', ') : null;
    const added = d.added_by ? d.added_by.name : null;
    return [
      ['Taken', d.taken ? formatInstant(d.taken) : null],
      ['Place', d.place],
      ['Position', position],
      ['Camera', d.camera],
      ['Lens', d.lens],
      ['Exposure', d.exposure],
      ['File', d.file_name],
      ['People', people],
      ['Added by', added],
    ].filter((r): r is [string, string] => r[1] !== null && r[1] !== '');
  });

  function onkeydown(e: KeyboardEvent): void {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === 'ArrowLeft' && index > 0) onindex(index - 1);
    else if (e.key === 'ArrowRight' && index < photos.length - 1) onindex(index + 1);
    else return;
    e.preventDefault();
  }
</script>

<svelte:window {onkeydown} />

<Modal
  label="Photo viewer"
  {onclose}
  scrim="bg-black/95"
  panelClass="flex h-full w-full max-w-[96vw] flex-col"
  data-testid="link-viewer"
>
  <div class="flex shrink-0 items-center gap-2 pb-2 text-fg-1">
    <span class="min-w-0 flex-1 truncate text-body tabular-nums text-fg-2">
      {index + 1} of {photos.length.toLocaleString()}
    </span>
    <Button
      variant="ghost"
      size="sm"
      icon="chevron-left"
      aria-label="Previous photo"
      disabled={index === 0}
      onclick={() => onindex(index - 1)}
      data-testid="link-viewer-prev"
    />
    <Button
      variant="ghost"
      size="sm"
      icon="chevron-right"
      aria-label="Next photo"
      disabled={index >= photos.length - 1}
      onclick={() => onindex(index + 1)}
      data-testid="link-viewer-next"
    />
    <Button
      variant="ghost"
      size="sm"
      icon="info"
      aria-label="Details"
      aria-pressed={panel}
      onclick={() => (panel = !panel)}
      data-testid="link-viewer-details-toggle"
    />
    {#if photo?.media_kind !== 'video' && detail?.can_download && detail.download_url}
      <!-- eslint-disable svelte/no-navigation-without-resolve -- the file is served by the API, not a SvelteKit route -->
      <a
        class="btn btn-sm"
        href={resolveApiUrl(detail.download_url)}
        download
        data-testid="link-viewer-download"
      >
        <Icon name="download" size={16} />
        Download
      </a>
      <!-- eslint-enable svelte/no-navigation-without-resolve -->
    {/if}
    <Button variant="ghost" size="sm" icon="x" aria-label="Close" onclick={onclose} />
  </div>

  <div class="flex min-h-0 flex-1 flex-col gap-3 md:flex-row">
    <div
      class="flex min-h-0 flex-1 items-center justify-center overflow-hidden rounded-card bg-surface-0"
    >
      {#if photo}
        {#if photo.media_kind === 'video' && photo.playback_url}
          <SharedVideo
            playbackUrl={photo.playback_url}
            downloadUrl={photo.download_url}
            label={photo.taken
              ? `Video taken ${formatInstant(photo.taken)}`
              : `Video ${index + 1}`}
          />
        {:else}
          <SharedPicture
            class="max-h-full max-w-full object-contain"
            src={photo.preview_url}
            pending={photo.picture_pending}
            alt={photo.taken
              ? `Photo taken ${formatInstant(photo.taken)}`
              : `Photo ${index + 1}`}
            width={photo.width}
            height={photo.height}
            data-testid="link-viewer-image"
          />
        {/if}
      {/if}
    </div>
    {#if panel}
      <aside
        class="max-h-[40%] w-full shrink-0 overflow-auto rounded-card border border-line bg-surface-1 p-3 md:max-h-full md:w-72"
        aria-label="Photo details"
        data-testid="link-viewer-details"
      >
        {#if failed}
          <p class="text-body text-danger-text" role="alert">{failed}</p>
        {:else if !detail}
          <Skeleton lines={5} />
        {:else if rows.length === 0}
          <p class="text-body text-fg-2">There are no details to show for this photo.</p>
        {:else}
          <dl class="space-y-2">
            {#each rows as [name, value] (name)}
              <div>
                <dt class="text-meta text-fg-2">{name}</dt>
                <dd class="text-body break-words text-fg-1">{value}</dd>
              </div>
            {/each}
          </dl>
        {/if}
      </aside>
    {/if}
  </div>
</Modal>
