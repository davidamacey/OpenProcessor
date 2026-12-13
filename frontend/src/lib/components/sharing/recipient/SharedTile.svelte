<script lang="ts">
  /**
   * One shared photo at its laid-out box: the served thumbnail, "added by" along the bottom (the
   * name as text), and what the screen's mode adds: a check (select to remove), or two buttons
   * that move the photo one place earlier or later. The picture address is the served one.
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { SharedPhoto } from '$contracts/ts/libraryWire';
  import { formatDuration } from '$lib/format/duration';
  import { photoLabel } from '$lib/sharing/recipient';
  import SharedPicture from '../SharedPicture.svelte';
  import type { Box } from '$lib/library/timelineLayout';

  interface Props {
    photo: SharedPhoto;
    box: Box;
    mode: 'view' | 'select' | 'arrange';
    selected: boolean;
    first?: boolean;
    last?: boolean;
    onopen: () => void;
    ontoggle?: () => void;
    onmove?: (step: -1 | 1) => void;
  }
  let {
    photo,
    box,
    mode,
    selected,
    first = false,
    last = false,
    onopen,
    ontoggle,
    onmove,
  }: Props = $props();

  const label = $derived(photoLabel(photo));
  const pick = $derived(mode === 'select');
  // Only a photo the served flag lets this person remove can be chosen for removal.
  const chooseable = $derived(!pick || photo.can_remove);
</script>

<div
  class="group absolute focus-within:z-10"
  style:top="{box.top}px"
  style:left="{box.left}px"
  style:width="{box.width}px"
  style:height="{box.height}px"
  role="listitem"
  data-testid="shared-tile"
  data-image-id={photo.image_id}
>
  <button
    type="button"
    class="relative size-full overflow-hidden rounded-chip bg-surface-2 {selected
      ? 'ring-2 ring-accent'
      : ''} {chooseable ? '' : 'opacity-50'}"
    aria-label={pick ? `${label}${selected ? ', selected' : ''}` : label}
    aria-pressed={pick ? selected : undefined}
    title={label}
    disabled={!chooseable}
    onclick={pick ? () => ontoggle?.() : onopen}
    data-testid="shared-photo"
  >
    <SharedPicture
      src={photo.thumbnail_url}
      pending={photo.picture_pending}
      loading="lazy"
      class="size-full object-cover"
    />
    {#if photo.media_kind === 'video'}
      <span
        class="pointer-events-none absolute right-1 bottom-1 flex items-center gap-1 rounded-chip bg-black/60 px-1.5 py-0.5 text-caption text-white"
        data-testid="video-badge"
      >
        <Icon name="play" size={12} />
        {#if photo.duration_s !== null}{formatDuration(photo.duration_s)}{/if}
      </span>
    {/if}
    {#if photo.added_by}
      <span
        class="pointer-events-none absolute inset-x-0 bottom-0 truncate bg-black/60 px-2 py-1 text-left text-caption text-white"
        data-testid="added-by"
        title="Added by {photo.added_by.name}"
      >
        {photo.added_by.name}
      </span>
    {/if}
    {#if selected}
      <span
        class="absolute top-1 left-1 flex size-6 items-center justify-center rounded-full bg-accent-fill text-white"
      >
        <Icon name="check" size={14} />
      </span>
    {/if}
  </button>
  {#if mode === 'arrange'}
    <div class="absolute top-1 right-1 flex gap-1">
      <Button
        size="sm"
        icon="chevron-left"
        aria-label="Move earlier"
        disabled={first}
        onclick={() => onmove?.(-1)}
        data-testid="move-earlier"
      />
      <Button
        size="sm"
        icon="chevron-right"
        aria-label="Move later"
        disabled={last}
        onclick={() => onmove?.(1)}
        data-testid="move-later"
      />
    </div>
  {/if}
</div>
