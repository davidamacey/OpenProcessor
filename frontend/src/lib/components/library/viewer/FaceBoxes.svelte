<script lang="ts">
  /**
   * The faces of a photo drawn over it, on request: a box per served face (normalized corners)
   * and the person's served name under it, or a plain "Unnamed person" when there is none. The
   * boxes are positioned in percent, so they follow the picture at any zoom.
   */
  import type { PhotoFaceWire } from '$contracts/ts/libraryWire';

  interface Props {
    faces: PhotoFaceWire[];
  }
  let { faces }: Props = $props();
</script>

<div class="pointer-events-none absolute inset-0" data-testid="face-boxes">
  {#each faces as face (face.face_id)}
    {@const [x1, y1, x2, y2] = face.box}
    <div
      class="absolute rounded-chip border-2 border-info"
      style:left="{x1 * 100}%"
      style:top="{y1 * 100}%"
      style:width="{(x2 - x1) * 100}%"
      style:height="{(y2 - y1) * 100}%"
      data-testid="face-box"
      data-face-id={face.face_id}
    >
      <span
        class="absolute top-full left-0 mt-0.5 max-w-40 truncate rounded-chip bg-surface-3 px-1.5 py-0.5 text-caption text-fg-1"
        title={face.name ?? 'Unnamed person'}>{face.name ?? 'Unnamed person'}</span
      >
    </div>
  {/each}
</div>
