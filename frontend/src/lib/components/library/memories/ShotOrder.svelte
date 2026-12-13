<script lang="ts">
  /**
   * The photos of the slideshow in the order they play, each with Move earlier and Move later.
   * The cover is marked; which photo is the cover is the server's. Each can be taken out of the
   * memory when `onremove` is given; `lockedReason` says why that is not possible right now.
   */
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import type { MemoryPhoto, TimelineDocument } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';

  interface Props {
    timeline: TimelineDocument;
    photos: ReadonlyMap<string, MemoryPhoto>;
    onmove: (from: number, to: number) => void;
    onremove?: (imageId: string) => void;
    /** Set while taking a photo out cannot be done; shown as the buttons' tooltip. */
    lockedReason?: string | null;
  }
  let { timeline, photos, onmove, onremove, lockedReason = null }: Props = $props();
  const last = $derived(timeline.items.length - 1);
</script>

<ol
  class="flex flex-col gap-1"
  aria-label="Photos in play order"
  data-testid="shot-order"
>
  {#each timeline.items as shot, i (shot.image_id)}
    {@const photo = photos.get(shot.image_id)}
    <li class="flex items-center gap-2 rounded-control px-1 py-1" data-testid="shot-row">
      <span class="w-6 shrink-0 text-right text-meta text-fg-3 tabular-nums">
        {i + 1}
      </span>
      {#if photo}
        <span class="relative size-10 shrink-0">
          <img
            src={resolveApiUrl(photo.thumbnail_url)}
            alt={photo.alt}
            class="size-full rounded-control bg-surface-2 object-cover"
          />
          <RedactLayer
            boxes={photo.redact}
            pending={photo.redact_pending}
            aspect={photo.aspect}
          />
        </span>
      {/if}
      <span class="flex min-w-0 flex-1 flex-col items-start gap-0.5">
        <span
          class="line-clamp-2 text-body break-words text-fg-1"
          title={shot.caption ?? photo?.alt ?? 'Photo'}
          data-testid="shot-caption"
        >
          {shot.caption ?? photo?.alt ?? 'Photo'}
        </span>
        {#if photo?.role === 'cover'}<Chip tone="accent">Cover</Chip>{/if}
      </span>
      <Button
        size="sm"
        icon="arrow-up"
        aria-label="Move photo {i + 1} earlier"
        title={i === 0 ? 'Already the first photo' : 'Move earlier'}
        disabled={i === 0}
        class="touch:min-h-11 touch:min-w-11"
        onclick={() => onmove(i, i - 1)}
        data-testid="shot-earlier"
      />
      <Button
        size="sm"
        icon="arrow-down"
        aria-label="Move photo {i + 1} later"
        title={i === last ? 'Already the last photo' : 'Move later'}
        disabled={i === last}
        class="touch:min-h-11 touch:min-w-11"
        onclick={() => onmove(i, i + 1)}
        data-testid="shot-later"
      />
      {#if onremove}
        <Button
          size="sm"
          icon="image-minus"
          aria-label="Remove photo {i + 1} from the memory"
          title={lockedReason ?? 'Remove from memory'}
          disabled={lockedReason !== null}
          class="touch:min-h-11 touch:min-w-11"
          onclick={() => onremove(shot.image_id)}
          data-testid="shot-remove"
        />
      {/if}
    </li>
  {/each}
</ol>
