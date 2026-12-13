<script lang="ts">
  /**
   * The blur and cover of faces and plates drawn over a picture, in the picture's own
   * coordinates: one element per served box (`blur` is a backdrop blur of what is under it, every
   * other style an opaque cover, so a style this build does not know covers rather than shows).
   * While `pending` the server has not found every box yet: the whole picture is covered. A video
   * gives `spans` and the playhead `time`; a span is drawn only from its start up to its end.
   * Mount it in the stage overlay, or as the last child of a picture's box, so it follows the
   * picture. A thumbnail that is cropped or letterboxed by its frame (`object-cover` or
   * `object-contain`) gives its `aspect` (width over height) and `fit`: the boxes are then placed
   * in the picture's own rectangle inside the frame, which is sized with container query units. It draws what is served and decides nothing; the stored bytes are untouched.
   */
  import Icon from '$components/ui/Icon.svelte';
  import type { RedactBox, RedactSpan } from '$contracts/ts/libraryWire';

  interface Props {
    boxes?: readonly RedactBox[];
    spans?: readonly RedactSpan[];
    /** The playhead in served seconds; a span is drawn only once this is set. */
    time?: number;
    pending?: boolean;
    /** Width over height of the picture; unset when the picture fills the frame exactly. */
    aspect?: number;
    /** How the frame holds the picture: `cover` crops it, `contain` letterboxes it. */
    fit?: 'cover' | 'contain';
  }
  let {
    boxes = [],
    spans = [],
    time,
    pending = false,
    aspect,
    fit = 'cover',
  }: Props = $props();

  const live = $derived(
    time === undefined ? [] : spans.filter((s) => s.t0_s <= time && time < s.t1_s),
  );
  const drawn = $derived<readonly RedactBox[]>(pending ? [] : [...boxes, ...live]);
</script>

{#if pending}
  <div
    class="pointer-events-none absolute inset-0 flex items-center justify-center bg-surface-3 text-fg-3"
    data-testid="redact-pending"
  >
    <Icon name="eye-off" size={28} />
  </div>
{/if}
{#snippet elements()}
  {#each drawn as r, i (i)}
    {@const [x1, y1, x2, y2] = r.box}
    <div
      class="pointer-events-none absolute {r.style === 'blur'
        ? 'backdrop-blur-lg'
        : 'bg-surface-3'}"
      style:left="{x1 * 100}%"
      style:top="{y1 * 100}%"
      style:width="{(x2 - x1) * 100}%"
      style:height="{(y2 - y1) * 100}%"
      data-testid="redact-box"
      data-style={r.style === 'blur' ? 'blur' : 'cover'}
      data-kind={r.kind}
    ></div>
  {/each}
{/snippet}

{#if aspect !== undefined}
  <div
    class="pointer-events-none absolute inset-0 overflow-hidden"
    style="container-type: size"
  >
    <div
      class="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2"
      style:aspect-ratio={aspect}
      style:width={fit === 'cover'
        ? `max(100cqw, calc(100cqh * ${aspect}))`
        : `min(100cqw, calc(100cqh * ${aspect}))`}
      data-testid="redact-picture"
    >
      {@render elements()}
    </div>
  </div>
{:else}
  {@render elements()}
{/if}
