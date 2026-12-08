<script lang="ts">
  /**
   * One face of a person: the picture, a check that selects it, a small label when the face is
   * confirmed or only suggested, and a link to the photo it is in. A press on the picture
   * selects; faces are never opened by accident.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import type { FaceCard } from '$contracts/ts/libraryWire';
  import FaceImage from '$lib/components/library/people/FaceImage.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { CHECK_SHOWN_ON_REACH, checkClass } from '$lib/library/selectCheck';

  interface Props {
    face: FaceCard;
    selected: boolean;
    /** The face was pressed (a Shift press is a range, which the caller reads from the event). */
    onpress: (e: MouseEvent) => void;
    /** The link to the face's photo is followed. */
    onopen?: () => void;
    /** The tile is on the first screen: its picture is fetched at once and first. */
    eager?: boolean;
  }
  let { face, selected, onpress, onopen, eager = false }: Props = $props();

  const STATE_LABEL: Record<string, string> = {
    confirmed: 'Confirmed',
    suggested: 'Suggested',
    unassigned: 'Not grouped',
  };
  const stateLabel = $derived(STATE_LABEL[face.state]);
  const photoPath = $derived(
    `/library/photo/${encodeURIComponent(face.image_id)}` as const,
  );
</script>

<div
  class="group relative"
  data-testid="face-tile"
  data-face-id={face.face_id}
  data-image-id={face.image_id}
>
  <button
    type="button"
    class="block w-full rounded-control focus-visible:outline-2 focus-visible:outline-accent {selected
      ? 'ring-2 ring-accent ring-offset-2 ring-offset-surface-0'
      : ''}"
    aria-label="{selected ? 'Deselect' : 'Select'} face{stateLabel
      ? `, ${stateLabel.toLowerCase()}`
      : ''}"
    aria-pressed={selected}
    title={selected ? 'Deselect' : 'Select'}
    onclick={onpress}
  >
    <FaceImage
      url={face.thumbnail_url}
      {eager}
      class="aspect-square w-full rounded-control"
    />
  </button>
  <span
    class="pointer-events-none absolute top-1 left-1 flex size-6 items-center justify-center text-white drop-shadow"
    aria-hidden="true"
    data-testid="face-check"
  >
    <Icon
      name={selected ? 'circle-check' : 'circle'}
      size={20}
      class={checkClass(selected)}
    />
  </span>
  {#if stateLabel}
    <span
      class="pointer-events-none absolute bottom-1 left-1 rounded-chip bg-black/60 px-1.5 py-0.5 text-caption text-white"
      data-testid="face-state"
    >
      {stateLabel}
    </span>
  {/if}
  <a
    href={resolve(libraryHref(photoPath) as '/')}
    class="absolute right-1 bottom-1 flex size-8 items-center justify-center rounded-full bg-black/60 text-white touch:size-9 {CHECK_SHOWN_ON_REACH}"
    aria-label="Open the photo of this face"
    title="Open the photo"
    onclick={onopen}
  >
    <Icon name="external-link" size={14} />
  </a>
</div>
