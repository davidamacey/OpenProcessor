<script lang="ts">
  /**
   * The Live Photo motion, laid over the viewer's picture: the served `motion` file plays, muted,
   * while the pointer is over the picture or held down on it, or while the Live button is on
   * (the way for a keyboard and a touch screen); the button is pressed while the clip plays and
   * a second press stops it. The still stays under it and comes back when the clip ends,
   * stops, or cannot be played; then a line says so and the button tries again.
   * A photo with no motion file draws nothing.
   */
  import Icon from '$components/ui/Icon.svelte';
  import { resolveApiUrl } from '$lib/api';
  import type { PhotoDetail } from '$contracts/ts/libraryWire';
  import { motionFile } from '$components/library/bundles/bundleView';

  let { photo }: { photo: PhotoDetail } = $props();

  const motion = $derived(motionFile(photo));

  let hovering = $state(false);
  let pressing = $state(false);
  let pinned = $state(false);
  let playing = $state(false);
  let failed = $state(false);
  let ended = $state(false);

  const active = $derived((hovering || pressing || pinned) && !failed && !ended);

  // A different photo starts from rest.
  $effect(() => {
    void photo.image_id;
    hovering = pressing = pinned = playing = failed = ended = false;
  });

  function enter(e: PointerEvent) {
    if (e.pointerType === 'touch') return;
    ended = false;
    hovering = true;
  }
  function leave() {
    hovering = false;
    ended = false;
  }
  function down(e: PointerEvent) {
    if (e.pointerType !== 'touch') return;
    ended = false;
    pressing = true;
  }
  function up() {
    pressing = false;
    ended = false;
  }
  function toggle() {
    if (failed) {
      failed = false;
      pinned = true;
      return;
    }
    if (active) {
      // A second press stops the clip even while the pointer is still over the picture; it
      // plays again after the pointer leaves and comes back.
      pinned = hovering = pressing = false;
      ended = true;
      return;
    }
    ended = false;
    pinned = true;
  }
  function stopped() {
    playing = false;
    ended = true;
    pinned = false;
  }
  function broke() {
    playing = false;
    failed = true;
    pinned = false;
  }
</script>

{#if motion}
  <div
    class="absolute inset-0"
    role="presentation"
    onpointerenter={enter}
    onpointerleave={leave}
    onpointerdown={down}
    onpointerup={up}
    onpointercancel={up}
    data-testid="motion-player"
  >
    {#if active}
      <video
        src={resolveApiUrl(motion.path)}
        class="absolute inset-0 size-full bg-surface-2 object-contain transition-opacity duration-150 {playing
          ? 'opacity-100'
          : 'opacity-0'}"
        autoplay
        muted
        playsinline
        aria-hidden="true"
        data-testid="motion-video"
        onplaying={() => (playing = true)}
        onended={stopped}
        onerror={broke}
      ></video>
    {/if}
    <button
      type="button"
      class="absolute top-2 left-2 flex min-h-8 items-center gap-1.5 rounded-full bg-black/60 px-2.5 text-meta text-white hover:bg-black/75 max-md:min-h-11"
      aria-pressed={active}
      title={failed
        ? 'Try the Live Photo again'
        : 'Play the Live Photo. It also plays when you hover or press the photo.'}
      data-testid="motion-toggle"
      onclick={toggle}
    >
      <Icon
        name={active && !playing ? 'loader-circle' : 'live'}
        size={16}
        class={active && !playing ? 'animate-spin' : ''}
      />
      Live
    </button>
    {#if failed}
      <p
        class="absolute bottom-2 left-2 max-w-[calc(100%-1rem)] rounded-chip border border-warn-line bg-surface-3 px-2 py-1 text-meta text-warn-text"
        role="status"
        data-testid="motion-failed"
      >
        The motion could not be played. Press Live to try again.
      </p>
    {/if}
  </div>
{/if}
