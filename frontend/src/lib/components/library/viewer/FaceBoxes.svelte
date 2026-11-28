<script lang="ts">
  /**
   * The faces of a photo drawn over it, on request: a box per served face (normalized corners)
   * and the person's served name under it, or a plain "Unnamed person" when there is none. The
   * boxes are positioned in percent, so they follow the picture at any zoom. A face that
   * belongs to a person is a link to that person, so the keyboard reaches it with Tab; its name
   * is the tooltip. A face with no person has nowhere to go: its box is a focusable, disabled
   * button whose tooltip says it is not grouped into a person yet.
   */
  import { resolve } from '$app/paths';
  import type { PhotoFaceWire } from '$contracts/ts/libraryWire';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { UNGROUPED_FACE } from '$lib/library/ungroupedFace';

  interface Props {
    faces: PhotoFaceWire[];
  }
  let { faces }: Props = $props();

  const BOX = 'absolute rounded-chip border-2 border-info';
</script>

<div class="pointer-events-none absolute inset-0" data-testid="face-boxes">
  {#each faces as face (face.face_id)}
    {@const [x1, y1, x2, y2] = face.box}
    {@const name = face.name ?? 'Unnamed person'}
    {#snippet label()}
      <span
        class="absolute top-full left-0 mt-0.5 max-w-40 truncate rounded-chip bg-surface-3 px-1.5 py-0.5 text-caption text-fg-1"
      >
        {name}
      </span>
    {/snippet}
    {#if face.person_id}
      <a
        class="{BOX} pointer-events-auto focus-visible:border-accent"
        style:left="{x1 * 100}%"
        style:top="{y1 * 100}%"
        style:width="{(x2 - x1) * 100}%"
        style:height="{(y2 - y1) * 100}%"
        href={resolve(
          libraryHref(`/library/people/${encodeURIComponent(face.person_id)}`) as '/',
        )}
        title={name}
        aria-label="Open {name}"
        data-testid="face-box"
        data-face-id={face.face_id}
      >
        {@render label()}
      </a>
    {:else}
      <button
        type="button"
        class="{BOX} pointer-events-auto cursor-default focus-visible:border-accent"
        style:left="{x1 * 100}%"
        style:top="{y1 * 100}%"
        style:width="{(x2 - x1) * 100}%"
        style:height="{(y2 - y1) * 100}%"
        title="{name}: {UNGROUPED_FACE}"
        aria-label="{name}, {UNGROUPED_FACE.toLowerCase()}"
        aria-disabled="true"
        data-testid="face-box"
        data-face-id={face.face_id}
      >
        {@render label()}
      </button>
    {/if}
  {/each}
</div>
