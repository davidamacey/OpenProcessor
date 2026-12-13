<script lang="ts">
  /**
   * The Live Photo motion, laid over the viewer's picture: the served `motion` file plays, muted,
   * while the pointer is over the picture or a finger is held down on it, or while the Live button
   * is on (the way for a keyboard); the button is pressed while the clip plays and a second press
   * stops it. The clip is fetched only when one of these starts it, never with the page. The still
   * stays under it and comes back when the clip ends, stops, or cannot be played; then a line says
   * so and the button tries again. Live off (kept for the tab, `livePlayback`) and less motion asked
   * for (`prefers-reduced-motion`) stop the hover and the press from playing; the Live button
   * still does. A photo with no motion file draws nothing.
   *
   * What plays is what the server's plan says (`motion/playback`, the video player's own
   * controller): the clip as it is, or a remuxed or transcoded copy for a browser that cannot open
   * it. While a copy is prepared, or when none can be made, the served sentence is shown instead.
   */
  import '@videojs/html/media/hlsjs-video';
  import Icon from '$components/ui/Icon.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { releasesMedia } from '$lib/library/mediaRelease';
  import type { PhotoDetail } from '$contracts/ts/libraryWire';
  import { motionFile } from '$components/library/bundles/bundleView';
  import { openMotionPlayback } from '$components/library/bundles/motionPlayback';
  import type { PlaybackController } from '$components/library/video/playbackController.svelte';
  import { livePlayback } from '$lib/library/livePlayback.svelte';

  const UNPLAYABLE = 'The motion could not be played.';

  let { photo }: { photo: PhotoDetail } = $props();

  const motion = $derived(motionFile(photo));

  let hovering = $state(false);
  let pressing = $state(false);
  let pinned = $state(false);
  let playing = $state(false);
  let failed = $state(false);
  /** Why the clip is not playing: the server's sentence when it refused the plan. */
  let failedWhy = $state(UNPLAYABLE);
  let ended = $state(false);

  const active = $derived((hovering || pressing || pinned) && !failed && !ended);

  // The plan is asked for when the clip is first wanted, never with the page; a different photo
  // lets go of the plan and asks again.
  let controller = $state<PlaybackController | null>(null);
  let asking: AbortController | null = null;
  const photoId = $derived(photo.image_id);
  $effect(() => {
    void photoId;
    return () => {
      asking?.abort();
      asking = null;
      controller?.destroy();
      controller = null;
      brokenSrc = null;
    };
  });
  $effect(() => {
    if (!motion || !active || asking) return;
    const mine = (asking = new AbortController());
    void openMotionPlayback(photoId, { signal: mine.signal })
      .then((opened) => {
        if (mine.signal.aborted) opened.destroy();
        else controller = opened;
      })
      .catch((e: unknown) => {
        if (mine.signal.aborted) return;
        asking = null;
        failedWhy = apiErrorText(e);
        failed = true;
      });
  });
  const src = $derived(controller?.src ?? null);
  const note = $derived(controller && !src ? controller.note : '');

  // A different photo starts from rest; a new detail of the same photo (a flag changed) does not.
  $effect(() => {
    void photoId;
    hovering = pressing = pinned = playing = failed = ended = false;
    failedWhy = UNPLAYABLE;
  });

  function enter(e: PointerEvent) {
    if (e.pointerType === 'touch' || !livePlayback.gestureMayPlay()) return;
    ended = false;
    hovering = true;
  }
  function leave() {
    hovering = false;
    ended = false;
  }
  function down(e: PointerEvent) {
    if (e.pointerType !== 'touch' || !livePlayback.gestureMayPlay()) return;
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
  // The button is inside the picture, so reaching it is a hover; turning Live off ends the gestures.
  function toggleLive() {
    livePlayback.set(!livePlayback.on);
    if (!livePlayback.on) hovering = pressing = false;
  }
  function stopped() {
    playing = false;
    ended = true;
    pinned = false;
  }
  // A clip that gives no picture is asked about again once, naming the way that failed; the same
  // address failing twice ends the attempt.
  let brokenSrc: string | null = null;
  function broke() {
    playing = false;
    if (controller && src !== null && src !== brokenSrc) {
      brokenSrc = src;
      controller.onfailed();
      return;
    }
    failedWhy = UNPLAYABLE;
    failed = true;
    pinned = false;
  }
</script>

{#if motion}
  <div
    class="absolute inset-0 select-none [-webkit-touch-callout:none]"
    role="presentation"
    onpointerenter={enter}
    onpointerleave={leave}
    onpointerdown={down}
    onpointerup={up}
    onpointercancel={up}
    oncontextmenu={(e) => e.preventDefault()}
    data-testid="motion-player"
  >
    {#if active && src}
      {#if controller?.media === 'hls'}
        <hlsjs-video
          {src}
          class="absolute inset-0 size-full bg-surface-2 transition-opacity duration-150 {playing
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
        ></hlsjs-video>
      {:else}
        <video
          use:releasesMedia
          {src}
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
    {/if}
    <button
      type="button"
      class="absolute top-2 left-2 flex min-h-8 items-center gap-1.5 rounded-full bg-black/60 px-2.5 text-meta text-white hover:bg-black/75 touch:min-h-11"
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
    <button
      type="button"
      class="absolute top-2 left-20 flex min-h-8 items-center gap-1.5 rounded-full bg-black/60 px-2.5 text-meta text-white hover:bg-black/75 touch:min-h-11"
      aria-pressed={!livePlayback.on}
      title={livePlayback.on
        ? 'Turn Live off: hovering or pressing a photo no longer plays its motion'
        : 'Turn Live on: hovering or pressing a photo plays its motion'}
      data-testid="motion-live-off"
      onclick={toggleLive}
    >
      <Icon name="ban" size={16} />
      Live off
    </button>
    {#if active && note}
      <p
        class="absolute bottom-2 left-2 flex max-w-[calc(100%-1rem)] items-center gap-1.5 rounded-chip border border-info-line bg-surface-3 px-2 py-1 text-meta text-fg-1"
        role="status"
        data-testid="motion-note"
      >
        <Icon
          name={controller?.plan?.state === 'unavailable'
            ? 'triangle-alert'
            : 'loader-circle'}
          size={14}
          class={controller?.plan?.state === 'unavailable' ? '' : 'animate-spin'}
        />
        {note}
      </p>
    {:else if failed}
      <p
        class="absolute bottom-2 left-2 max-w-[calc(100%-1rem)] rounded-chip border border-warn-line bg-surface-3 px-2 py-1 text-meta text-warn-text"
        role="status"
        data-testid="motion-failed"
      >
        {failedWhy} Press Live to try again.
      </p>
    {/if}
  </div>
{/if}
