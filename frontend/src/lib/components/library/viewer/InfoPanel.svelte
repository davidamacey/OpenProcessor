<script lang="ts">
  /**
   * What the server knows about one photo, section by section: title and caption, when it was
   * taken, where, with what, the objects found, the text read from it, keywords, people, albums
   * and files. Every value says where it came from (the file, a GPS track, you). The mount
   * points `files`, `actions` and `info.panel` draw their fillers inside the panel; each is
   * empty, and shows nothing, until a filler is added.
   */
  import ClassChip from '$components/library/ClassChip.svelte';
  import FileFacts from '$components/library/bundles/FileFacts.svelte';
  import RenamePersonDialog from '$components/library/people/RenamePersonDialog.svelte';
  import PlateTextInPhoto from '$components/library/plates/PlateTextInPhoto.svelte';
  import PhoneHints from '$components/library/viewer/PhoneHints.svelte';
  import TextFields from '$components/library/viewer/TextFields.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { MediaMetadata, PhotoDetail } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getMediaMetadata } from '$lib/api_libraryMetadata';
  import { getPerson, patchPerson } from '$lib/api_libraryPeople';
  import { reprocessImage } from '$lib/api_reprocess';
  import { resolve } from '$app/paths';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { isVideoDetail, mediaNoun } from '$lib/library/mediaKind';
  import { projectHref } from '$lib/projectPaths';
  import { UNGROUPED_FACE } from '$lib/library/ungroupedFace';
  import {
    formatCoordinates,
    formatLocalTime,
    formatOffset,
    locationSource,
    textSource,
    timeSource,
  } from '$lib/library/metadataFormat';
  import { SLOTS } from '$lib/library/slots';
  import { toastStore } from '$stores/toast.svelte';

  export type EditKind = 'time' | 'place' | 'keywords' | 'gpx';
  interface Props {
    photo: PhotoDetail;
    /** Opens the dialog of an edit; the panel's edit buttons call it. */
    onedit: (kind: EditKind) => void;
    /** An edit was written or undone: read the photo again. */
    onchanged: () => void;
  }
  let { photo, onedit, onchanged }: Props = $props();
  const actions = $derived(SLOTS.actions.filter((a) => a.applies(photo)));

  // The sources of the values come from a second read; the values themselves show at once.
  let meta = $state.raw<MediaMetadata | null>(null);
  let metaStatus = $state<'loading' | 'ready' | 'failed'>('loading');
  let attempt = $state(0);

  $effect(() => {
    const id = photo.image_id;
    // A re-read photo (after an edit or an undo) means the sources may have changed too.
    void photo;
    void attempt;
    const ctrl = new AbortController();
    metaStatus = 'loading';
    getMediaMetadata(id, ctrl.signal).then(
      (m) => {
        meta = m;
        metaStatus = 'ready';
      },
      () => {
        if (!ctrl.signal.aborted) metaStatus = 'failed';
      },
    );
    return () => ctrl.abort();
  });

  /** The served age of each person on this photo (their age when it was taken), by person id. */
  const ages = $derived(
    new Map(
      photo.people.flatMap((p) =>
        p.age_years == null ? [] : [[p.person_id, p.age_years] as const],
      ),
    ),
  );

  const noun = $derived(mediaNoun(photo));
  const videoWithoutFaces = $derived(isVideoDetail(photo) && photo.faces.length === 0);

  /** The person being named, from a face with no name yet. */
  let naming = $state<string | null>(null);

  async function name(value: string): Promise<boolean> {
    if (!naming) return false;
    try {
      const current = await getPerson(naming);
      await patchPerson(naming, {
        name: value,
        hidden: null,
        cover_face_id: null,
        expected_revision: current.revision,
      });
    } catch (e) {
      toastStore.error(apiErrorText(e));
      return false;
    }
    toastStore.success(`Named ${value}`);
    onchanged();
    return true;
  }

  /** The served retry of a failed text read is running. */
  let retrying = $state(false);

  async function retryText(): Promise<void> {
    const scope = photo.text.retry_scope;
    if (scope !== 'ocr' || retrying) return;
    retrying = true;
    try {
      await reprocessImage(photo.image_id, { scopes: [scope], dry_run: false });
    } catch (e) {
      toastStore.error(apiErrorText(e));
      return;
    } finally {
      retrying = false;
    }
    onchanged();
  }

  const overrides = $derived(meta?.overrides ?? []);
  const known = $derived(metaStatus === 'ready');
  const capture = $derived(photo.capture);
  const where = $derived(capture.location);
  const camera = $derived(
    [capture.camera_make, capture.camera_model].filter(Boolean).join(' ') || null,
  );
  const keywords = $derived(
    meta?.keywords.map((k) => ({ path: k.path, source: k.source })) ??
      photo.keywords.map((path) => ({ path, source: '' })),
  );
</script>

{#snippet source(text: string | null)}
  {#if text && known}
    <p class="text-meta text-fg-3" data-testid="info-source">{text}</p>
  {:else if text === null}
    <!-- nothing to say -->
  {:else}
    <Skeleton class="mt-1 h-3 w-40" />
  {/if}
{/snippet}

{#snippet heading(id: string, text: string)}
  <h2 {id} class="mb-1 text-body font-semibold text-fg-1">{text}</h2>
{/snippet}

<div class="flex flex-col divide-y divide-line" data-testid="info-panel">
  {#if metaStatus === 'failed'}
    <div class="flex items-center gap-2 bg-warn-soft px-4 py-2" role="status">
      <p class="min-w-0 flex-1 text-meta text-warn-text">
        Where each value came from could not be read.
      </p>
      <Button size="sm" variant="ghost" icon="refresh-cw" onclick={() => attempt++}>
        Retry
      </Button>
    </div>
  {/if}

  <section
    class="px-4 py-3"
    aria-labelledby="info-title"
    data-testid="info-title-section"
  >
    {@render heading('info-title', 'Title and caption')}
    <p
      class="text-body {photo.title ? 'text-fg-1' : 'text-fg-3'}"
      data-testid="info-title"
    >
      {photo.title ?? 'No title'}
    </p>
    {@render source(textSource('title', photo.title, overrides))}
    <p
      class="mt-2 text-body whitespace-pre-line {photo.caption
        ? 'text-fg-1'
        : 'text-fg-3'}"
      data-testid="info-caption"
    >
      {photo.caption ?? 'No caption'}
    </p>
    {@render source(textSource('caption', photo.caption, overrides))}
    {#if photo.machine_caption}
      <div class="mt-2" data-testid="info-machine-caption">
        <p class="text-meta text-fg-2" data-testid="info-machine-caption-label">
          Written by a model{photo.machine_caption_model
            ? `: ${photo.machine_caption_model}`
            : ''}
        </p>
        <p class="text-body text-fg-1 whitespace-pre-line">{photo.machine_caption}</p>
      </div>
    {/if}
    <div class="mt-2">
      <TextFields
        mediaId={photo.image_id}
        title={photo.title}
        caption={photo.caption}
        {onchanged}
      />
    </div>
  </section>

  <section class="px-4 py-3" aria-labelledby="info-when">
    {@render heading('info-when', 'When')}
    <p class="text-body text-fg-1 tabular-nums" data-testid="info-time">
      {formatLocalTime(capture.taken_local)}
    </p>
    <p class="text-meta text-fg-2" data-testid="info-offset">
      {formatOffset(capture.offset_minutes)}
    </p>
    {@render source(timeSource(capture, overrides))}
    <div class="mt-2">
      <Button
        size="sm"
        variant="ghost"
        icon="capture-time"
        data-testid="edit-time"
        onclick={() => onedit('time')}
      >
        Change capture time
      </Button>
    </div>
  </section>

  <section class="px-4 py-3" aria-labelledby="info-where">
    {@render heading('info-where', 'Where')}
    {#if photo.place}
      <p class="flex items-center gap-1.5 text-body text-fg-1" data-testid="info-place">
        <Icon name="location" size={14} class="text-fg-3" />{photo.place.label}
      </p>
    {:else}
      <p class="text-body text-fg-3" data-testid="info-place">No place</p>
    {/if}
    {#if where}
      <p class="text-meta text-fg-2 tabular-nums" data-testid="info-coordinates">
        {formatCoordinates(where.latitude, where.longitude)}{where.precision === 'coarse'
          ? ' (approximate)'
          : ''}
      </p>
    {/if}
    {@render source(locationSource(capture, photo.track_id, overrides))}
    <div class="mt-2 flex flex-wrap gap-2">
      <Button
        size="sm"
        variant="ghost"
        icon="location"
        data-testid="edit-place"
        onclick={() => onedit('place')}
      >
        Set location
      </Button>
      <Button
        size="sm"
        variant="ghost"
        icon="track"
        data-testid="edit-gpx"
        onclick={() => onedit('gpx')}
      >
        Geotag from a GPX track
      </Button>
    </div>
  </section>

  {#if camera || capture.lens_model}
    <section class="px-4 py-3" aria-labelledby="info-camera">
      {@render heading('info-camera', 'Camera')}
      {#if camera}<p class="text-body text-fg-1">{camera}</p>{/if}
      {#if capture.lens_model}<p class="text-meta text-fg-2">{capture.lens_model}</p>{/if}
      {#if capture.focal_length_mm}
        <p class="text-meta text-fg-2 tabular-nums">
          {capture.focal_length_mm} mm{capture.focal_length_35mm
            ? ` (${capture.focal_length_35mm} mm in 35 mm terms)`
            : ''}
        </p>
      {/if}
    </section>
  {/if}

  {#if photo.quality_facts.length > 0}
    <section class="px-4 py-3" aria-labelledby="info-quality">
      {@render heading('info-quality', 'Photo quality')}
      <ul class="flex flex-wrap gap-1.5" data-testid="info-quality">
        {#each photo.quality_facts as fact (fact.label)}
          <li>
            <Chip tone="neutral" title={fact.text}>{fact.label}: {fact.value}</Chip>
          </li>
        {/each}
      </ul>
    </section>
  {/if}

  <section class="px-4 py-3" aria-labelledby="info-objects">
    {@render heading('info-objects', 'Objects found')}
    {#if photo.objects.length === 0}
      <p class="text-body text-fg-3">No objects were found in this {noun}</p>
    {:else}
      <ul class="flex flex-wrap gap-1.5" data-testid="info-objects">
        {#each photo.objects as o (o.class_name)}
          <li class="flex items-center gap-1">
            <ClassChip className={o.class_name} label={o.display_name} />
            <span class="text-meta text-fg-3 tabular-nums">
              {o.count.toLocaleString()}
            </span>
          </li>
        {/each}
      </ul>
    {/if}
  </section>

  <PlateTextInPhoto {photo} />

  <section class="px-4 py-3" aria-labelledby="info-text">
    {@render heading('info-text', `Text in the ${noun}`)}
    {#if photo.text.failure}
      <div class="space-y-2" data-testid="info-ocr-failed">
        <p class="text-body text-danger-text" data-testid="info-ocr">
          The text in this {noun} could not be read. {photo.text.failure}
        </p>
        {#if photo.text.retry_scope}
          <Button
            size="sm"
            icon="refresh-cw"
            loading={retrying}
            data-testid="info-ocr-retry"
            onclick={() => void retryText()}
          >
            Try again
          </Button>
        {/if}
      </div>
    {:else if !photo.text.available}
      <p class="text-body text-fg-3" data-testid="info-ocr">
        The text in this {noun} has not been read yet. It is read while {noun}s are
        processed;
        <a href={resolve(projectHref('/ingest'))}> see the progress on Ingest </a>.
      </p>
    {:else if photo.text.ocr === ''}
      <p class="text-body text-fg-3" data-testid="info-ocr">
        No text was found in this {noun}
      </p>
    {:else}
      <p class="text-body whitespace-pre-line text-fg-1" data-testid="info-ocr">
        {photo.text.ocr}
      </p>
    {/if}
  </section>

  <section class="px-4 py-3" aria-labelledby="info-keywords">
    {@render heading('info-keywords', 'Keywords')}
    {#if keywords.length === 0}
      <p class="text-body text-fg-3" data-testid="info-keywords">No keywords</p>
    {:else}
      <ul class="flex flex-wrap gap-1.5" data-testid="info-keywords">
        {#each keywords as k (k.path)}
          <li
            class="chip"
            title={k.source === 'user'
              ? 'Added by you'
              : k.source
                ? 'From the file'
                : undefined}
          >
            <Icon name="keyword" size={12} />{k.path}
          </li>
        {/each}
      </ul>
    {/if}
    <div class="mt-2">
      <Button
        size="sm"
        variant="ghost"
        icon="pencil"
        data-testid="edit-keywords"
        onclick={() => onedit('keywords')}
      >
        Edit keywords
      </Button>
    </div>
  </section>

  <!-- A video's people are listed, in the words of its analysis, under its player. -->
  {#if !videoWithoutFaces}
    <section class="px-4 py-3" aria-labelledby="info-people">
      {@render heading('info-people', 'People')}
      {#if photo.faces.length === 0}
        <p class="text-body text-fg-3" data-testid="info-people">
          No people were recognized
        </p>
      {:else}
        <ul class="flex flex-col gap-1" data-testid="info-people">
          {#each photo.faces as f (f.face_id)}
            <li class="flex flex-wrap items-center gap-x-2" data-testid="info-face">
              {#if f.person_id && f.name}
                <a
                  class="block min-h-6 py-0.5 text-body text-accent-text hover:underline touch:min-h-11 touch:py-2.5"
                  href={resolve(
                    libraryHref(
                      `/library/people/${encodeURIComponent(f.person_id)}`,
                    ) as '/',
                  )}
                >
                  {f.name}{#if ages.has(f.person_id)}<span data-testid="info-face-age">
                      , {ages.get(f.person_id)}
                    </span>{/if}
                </a>
              {:else}
                <span class="text-body text-fg-2">Unnamed person</span>
                {#if !f.person_id}
                  <span class="text-meta text-fg-3" data-testid="info-face-reason">
                    {UNGROUPED_FACE}
                  </span>
                {:else}
                  <Button
                    size="sm"
                    variant="ghost"
                    icon="pencil"
                    data-testid="name-person"
                    onclick={() => (naming = f.person_id)}
                  >
                    Name this person
                  </Button>
                {/if}
              {/if}
            </li>
          {/each}
        </ul>
      {/if}
    </section>
  {/if}

  <section class="px-4 py-3" aria-labelledby="info-albums">
    {@render heading('info-albums', 'Albums')}
    {#if photo.albums.length === 0}
      <p class="text-body text-fg-3" data-testid="info-albums">Not in any album</p>
    {:else}
      <ul class="flex flex-col gap-1" data-testid="info-albums">
        {#each photo.albums as a (a.album_id)}
          <li>
            <a
              class="block min-h-6 py-0.5 text-body text-accent-text hover:underline touch:min-h-11 touch:py-2.5"
              href={resolve(
                libraryHref(`/library/albums/${encodeURIComponent(a.album_id)}`) as '/',
              )}
            >
              {a.title}
            </a>
          </li>
        {/each}
      </ul>
    {/if}
  </section>

  <section class="px-4 py-3" aria-labelledby="info-files">
    {@render heading('info-files', 'File')}
    <p
      class="text-body break-all text-fg-1"
      title={photo.folder ? `${photo.folder}/${photo.file_name}` : photo.file_name}
      data-testid="info-file"
    >
      {photo.file_name}
    </p>
    <p class="text-meta text-fg-2 tabular-nums">
      {photo.width.toLocaleString()} × {photo.height.toLocaleString()} pixels
    </p>
    <FileFacts
      format={photo.file_format}
      sizeBytes={photo.file_size_bytes}
      href={photo.file_url}
      name={photo.file_name}
    />
    {#if photo.hdr_label}
      <p class="mt-1 text-meta text-fg-2" data-testid="info-hdr">{photo.hdr_label}</p>
    {/if}
    {#if photo.motion}
      <p
        class="mt-1 flex items-start gap-1.5 text-meta text-fg-2"
        data-testid="info-motion-note"
      >
        <Icon name="info" size={14} class="mt-0.5 shrink-0 text-fg-3" />{photo.motion
          .note}
      </p>
    {/if}
    {#each SLOTS.files as Filler, i (i)}<Filler {photo} />{/each}
  </section>

  {#if actions.length > 0}
    <section class="flex flex-wrap gap-2 px-4 py-3" aria-label="More about this {noun}">
      {#each actions as Action, i (i)}<Action.component {photo} />{/each}
    </section>
  {/if}
  <PhoneHints hints={photo.phone_hints} {noun} />
  {#each SLOTS['info.panel'] as Filler, i (i)}<Filler {photo} />{/each}
</div>

{#if naming}
  <RenamePersonDialog name={null} onsave={name} onclose={() => (naming = null)} />
{/if}
