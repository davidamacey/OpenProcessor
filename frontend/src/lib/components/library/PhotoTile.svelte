<script lang="ts">
  /**
   * One photo of the grid at its laid-out box: a button named by the served alt text. The
   * ThumbHash placeholder shows at once, the stored thumbnail that is sharp at the tile's size
   * fades in over it (`pictureSet`: the browser picks 360, 720 or 1600 px from `srcset` and
   * `sizes`; loaded at once and with high priority when the tile is on the first screen, lazily
   * below it, and stopped if the tile leaves the page before it finished). One badge
   * per served `badges` value that has an icon in the registry (a value without one shows
   * nothing), what fills the `tile.badge` mount point beside them, and the heart of a favourite. The round check at the top left selects the photo;
   * it shows on hover, on focus in the tile and on every tile while something is selected, never
   * on a touch screen at rest: a long press on the photo starts a selection there. A photo with
   * a served clip (`motion_url`), or a video with a served preview (`preview_url`, null until it
   * is prepared), plays it muted after a 300 ms hover (a mouse or pen only, and not when less
   * motion is asked for; a Live Photo's clip also not while Live is off). A Live Photo wears a
   * small LIVE badge. The clip is fetched only once the hover has rested; a finger's long press
   * selects, and the viewer plays the clip on a press. A Live Photo plays the address its served
   * playback plan gives (`motion/playback`), asked at the first hover, and plays nothing when the
   * plan has no clip a browser can open as it is; the viewer says why. A video found by what is in it (a search hit, a class, a person, a rule) says the time and the reason of its moment. A video shows its served length in words at the bottom right. While
   * the server serves `analysis_words` (there is no poster) the tile asks for no picture and shows a
   * video mark over those words; a picture that fails to load gives the same mark. The served blur
   * and cover boxes of the faces and plates are drawn over the picture (`RedactLayer`), and a tile
   * still waiting for them is covered.
   */
  import { badgeTitle } from '$components/library/bundles/bundleView';
  import FrameTileView from '$components/library/FrameTileView.svelte';
  import MomentBadge from '$components/library/MomentBadge.svelte';
  import { openMotionPlayback } from '$components/library/bundles/motionPlayback';
  import type { PlaybackController } from '$components/library/video/playbackController.svelte';
  import RedactLayer from '$components/privacy/RedactLayer.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import { ICONS, type IconName } from '$components/ui/iconRegistry';
  import type { PhotoTile as Tile, VideoMoment } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { abortUnfinished } from '$lib/actions/abortUnfinished';
  import { retryThumb } from '$lib/actions/retryThumb';
  import { releasesMedia } from '$lib/library/mediaRelease';
  import { placeholderUrl } from '$lib/library/placeholder';
  import { pictureSet } from '$lib/library/thumbnailSet';
  import { firstScreen } from '$lib/actions/firstScreen';
  import { longPress } from '$lib/actions/longPress';
  import { HoverPlay } from '$lib/library/hoverPlay.svelte';
  import { livePlayback } from '$lib/library/livePlayback.svelte';
  import { CHECK_SHOWN_ON_HOVER, checkClass } from '$lib/library/selectCheck';
  import { SLOTS } from '$lib/library/slots';
  import type { Box } from '$lib/library/timelineLayout';

  interface Props {
    /** A search hit of a video also carries the moment it matched. */
    photo: Tile & { moment?: VideoMoment | null };
    box: Box;
    month: string;
    selected: boolean;
    /** Something is selected: the checks show on every tile. */
    selecting: boolean;
    /** The tile itself was pressed (open it, or select with a modifier or while selecting). */
    onpress: (e: MouseEvent) => void;
    /** The check was pressed. */
    oncheck: (e: MouseEvent) => void;
  }
  let { photo, box, month, selected, selecting, onpress, oncheck }: Props = $props();

  let loaded = $state(false);
  let pending = $state(false);
  const hover = new HoverPlay();
  $effect(() => () => hover.leave());
  const placeholder = $derived(placeholderUrl(photo.thumbhash));
  const moment = $derived(photo.moment ?? null);
  // The tile's name: a moment adds its clock and reason, which a narrow tile does not show.
  const name = $derived(
    [
      photo.alt,
      moment ? `${moment.time_words}: ${moment.why_words}` : null,
      photo.media_kind === 'video' ? photo.analysis_words : null,
    ]
      .filter(Boolean)
      .join('. '),
  );
  // A video found at a moment shows the storyboard tile of that second over its poster.
  const picture = $derived(pictureSet(photo.thumbnail_url, photo.aspect, box.width));
  const badges = $derived(photo.badges.filter((b): b is IconName => b in ICONS));
  const fillers = SLOTS['tile.badge'];
  const isVideo = $derived(photo.media_kind === 'video');
  // The served words of a video with no poster: a picture request could only fail.
  const noPoster = $derived(isVideo ? (photo.analysis_words ?? null) : null);
  // A moving preview has no served boxes for its later frames: a tile that carries a blur or a
  // cover, or waits for one, plays nothing.
  const covered = $derived(photo.redact.length > 0 || photo.redact_pending);
  const clip = $derived(covered ? null : (photo.motion_url ?? photo.preview_url));
  // A Live Photo's clip is the plan's address, asked once at the first hover; a video's is its preview.
  let plan = $state<PlaybackController | null>(null);
  let asked = false;
  $effect(() => {
    if (!hover.playing || !photo.motion_url || asked) return;
    asked = true;
    const id = photo.image_id;
    void openMotionPlayback(id)
      .then((opened) => (plan = opened))
      .catch(() => (asked = false));
  });
  $effect(() => () => plan?.destroy());
  const clipSrc = $derived(
    photo.motion_url
      ? plan?.media === 'video'
        ? plan.src
        : null
      : photo.preview_url
        ? resolveApiUrl(photo.preview_url)
        : null,
  );
</script>

<div
  class="group absolute focus-within:z-10"
  style:top="{box.top}px"
  style:left="{box.left}px"
  style:width="{box.width}px"
  style:height="{box.height}px"
  data-testid="photo-tile-box"
>
  <button
    type="button"
    class="@container relative size-full overflow-hidden rounded-chip bg-surface-2 bg-cover bg-center"
    style:background-image={placeholder ? `url(${placeholder})` : undefined}
    aria-label={name}
    title={name}
    data-testid="photo-tile"
    data-image-id={photo.image_id}
    data-month={month}
    data-selected={selected || undefined}
    onclick={onpress}
    onpointerenter={clip
      ? (e) => {
          if (photo.motion_url && !livePlayback.on) return;
          hover.enter(e.pointerType);
        }
      : undefined}
    onpointerleave={clip ? () => hover.leave() : undefined}
    use:longPress={{ onlongpress: (e) => oncheck(e) }}
  >
    {#if noPoster === null}
      <img
        src={picture.src}
        srcset={picture.srcset}
        sizes={picture.sizes}
        alt=""
        loading="lazy"
        decoding="async"
        draggable="false"
        {@attach firstScreen}
        {@attach abortUnfinished}
        {@attach retryThumb()}
        class="size-full object-cover transition duration-200 ease-out {loaded
          ? 'opacity-100'
          : 'opacity-0'} {selected ? 'scale-90 rounded-control' : ''}"
        onload={() => {
          loaded = true;
          pending = false;
        }}
        onerror={() => (pending = isVideo)}
      />
    {/if}
    {#if moment?.frame}
      <FrameTileView frame={moment.frame} class="absolute inset-0" />
    {/if}
    {#if pending || noPoster !== null}
      <span
        class="absolute inset-0 flex flex-col items-center justify-center gap-1 px-1 pt-1 pb-7 text-fg-2"
        data-testid="tile-pending"
      >
        <Icon name="video" size={28} class="shrink-0" />
        {#if noPoster}
          <span class="line-clamp-3 text-center text-meta">{noPoster}</span>
        {/if}
      </span>
    {/if}
    {#if hover.playing && clipSrc}
      <video
        use:releasesMedia
        class="absolute inset-0 size-full object-cover"
        src={clipSrc}
        muted
        loop
        autoplay
        playsinline
        preload="auto"
        aria-hidden="true"
        tabindex="-1"
        data-testid="tile-clip"
      ></video>
    {/if}
    <RedactLayer boxes={photo.redact} pending={photo.redact_pending} />
  </button>
  {#if selected}
    <span
      class="pointer-events-none absolute inset-0 rounded-chip ring-2 ring-accent ring-inset"
      aria-hidden="true"
    ></span>
  {/if}
  <button
    type="button"
    class="absolute top-0 left-0 flex size-8 items-center justify-center text-white drop-shadow transition-opacity touch:size-11 touch:items-start touch:justify-start touch:p-1.5 {selected ||
    selecting
      ? 'opacity-100'
      : CHECK_SHOWN_ON_HOVER}"
    aria-label="Select {photo.alt}"
    aria-pressed={selected}
    tabindex={-1}
    title={selected ? 'Deselect' : 'Select'}
    data-testid="photo-check"
    onclick={oncheck}
  >
    <Icon
      name={selected ? 'circle-check' : 'circle'}
      size={20}
      class={checkClass(selected)}
    />
  </button>
  {#if badges.length > 0 || fillers.length > 0}
    <span
      class="pointer-events-none absolute top-1 right-1 flex gap-1"
      data-testid="tile-badges"
    >
      {#each badges as badge (badge)}
        <span
          class="flex items-center gap-1 rounded-full bg-black/50 p-1 text-white {badge ===
          'live'
            ? 'pr-1.5'
            : ''}"
          data-badge={badge}
          title={badgeTitle(badge)}
        >
          <Icon name={badge} size={12} label={badgeTitle(badge)} />
          {#if badge === 'live'}<span class="text-meta leading-none font-semibold">
              LIVE
            </span>{/if}
        </span>
      {/each}
      {#each fillers as Filler, i (i)}
        <Filler {photo} />
      {/each}
    </span>
  {/if}
  {#if moment}
    <MomentBadge {moment} />
  {/if}
  {#if isVideo}
    <span
      class="pointer-events-none absolute right-1 bottom-1 flex items-center gap-1 rounded-chip bg-black/50 px-1.5 py-0.5 text-meta text-white tabular-nums"
      data-testid="tile-duration"
    >
      <Icon name="play" size={12} class="fill-current" />
      {#if photo.duration_words}{photo.duration_words}{/if}
    </span>
  {/if}
  {#if photo.favourite}
    <span class="pointer-events-none absolute bottom-1 left-1 text-white drop-shadow">
      <Icon name="favourite" size={16} class="fill-current" />
    </span>
  {/if}
</div>
