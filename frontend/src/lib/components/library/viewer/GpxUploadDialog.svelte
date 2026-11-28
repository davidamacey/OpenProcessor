<script lang="ts">
  /**
   * Place photos from a GPS track: upload GPX files (from a GPS device or a phone), pick a
   * track, say how far the camera's clock was out, and the server's dry run shows which photos
   * would get a position and which. Apply records one operation that Undo takes back. Photos
   * that already have a position are the server's call, and its sentence is shown.
   */
  import { untrack } from 'svelte';
  import EditDialog from '$components/library/viewer/EditDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { TrackCard } from '$contracts/ts/libraryWire';
  import { getTracks, postGeotag, uploadGpx } from '$lib/api_libraryMetadata';
  import { apiErrorText } from '$lib/api_errors';
  import { plural } from '$lib/format/plural';
  import { EditSession } from '$lib/library/metadataEdit.svelte';
  import { formatLocalTime } from '$lib/library/metadataFormat';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    mediaIds: string[];
    onclose: () => void;
    onchanged: () => void;
  }
  let { mediaIds, onclose, onchanged }: Props = $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let tracks = $state.raw<TrackCard[]>([]);
  let selected = $state<string | null>(null);
  let uploading = $state(false);
  let clockMinutes = $state(0);
  let picker = $state<HTMLInputElement | null>(null);
  const session = new EditSession();

  async function load(): Promise<void> {
    status = 'loading';
    try {
      tracks = (await getTracks()).tracks;
      status = 'ready';
    } catch (e) {
      error = e;
      status = 'failed';
    }
  }
  $effect(() => {
    untrack(() => void load());
  });

  async function upload(files: FileList | null): Promise<void> {
    if (!files || files.length === 0) return;
    uploading = true;
    try {
      const added = (await uploadGpx([...files])).tracks;
      toastStore.success(`${plural(added.length, 'track')} added`);
      await load();
      if (added[0]) selected = added[0].track_id;
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
    uploading = false;
    if (picker) picker.value = '';
  }

  const request = $derived(
    selected
      ? {
          trackId: selected,
          selection: { media_ids: mediaIds, filter: null },
          camera_offset_minutes: Number(clockMinutes) || 0,
        }
      : null,
  );

  $effect(() => {
    const req = request;
    untrack(() => {
      if (req) {
        session.schedule((dry) =>
          postGeotag(req.trackId, {
            selection: req.selection,
            camera_offset_minutes: req.camera_offset_minutes,
            dry_run: dry,
          }),
        );
      } else session.reset();
    });
    return () => session.reset();
  });

  const disabledReason = $derived(
    status === 'loading'
      ? 'The tracks are still loading'
      : status === 'failed'
        ? 'Load the tracks again first'
        : 'Upload or choose a track first',
  );

  async function apply(): Promise<void> {
    const req = request;
    if (!req) return;
    const ok = await session.apply(
      (dry) =>
        postGeotag(req.trackId, {
          selection: req.selection,
          camera_offset_minutes: req.camera_offset_minutes,
          dry_run: dry,
        }),
      (n) => `Position set from the track for ${n}`,
      onchanged,
    );
    if (ok) onclose();
  }
</script>

<EditDialog
  title="Geotag from a GPX track"
  help="Give photos a position from the route you recorded. Nothing is written until you apply."
  {session}
  applyLabel="Geotag from this track"
  valid={request !== null}
  idleText="Choose a track to see which photos would get a position."
  {disabledReason}
  onapply={() => void apply()}
  {onclose}
>
  <div>
    <div class="mb-1 flex items-center justify-between gap-2">
      <p class="text-meta text-fg-2" id="gpx-tracks-label">Track</p>
      <Button
        size="sm"
        icon="upload"
        loading={uploading}
        data-testid="gpx-upload"
        onclick={() => picker?.click()}
      >
        Upload GPX files
      </Button>
      <input
        bind:this={picker}
        class="hidden"
        type="file"
        accept=".gpx,application/gpx+xml"
        multiple
        tabindex="-1"
        aria-label="GPX files to upload"
        data-testid="gpx-file-input"
        onchange={(e) => void upload(e.currentTarget.files)}
      />
    </div>
    {#if status === 'loading'}
      <div class="flex flex-col gap-1.5" data-testid="gpx-loading">
        <Skeleton block class="h-10" />
        <Skeleton block class="h-10" />
      </div>
    {:else if status === 'failed'}
      <ErrorState title="The tracks did not load" {error} onretry={() => void load()} />
    {:else if tracks.length === 0}
      <p
        class="rounded-card border border-dashed border-line-strong p-3 text-meta text-fg-2"
        data-testid="gpx-empty"
      >
        There are no GPX tracks in this library yet. Upload a GPX file from your GPS
        device or phone.
      </p>
    {:else}
      <ul
        class="flex max-h-56 flex-col gap-1.5 overflow-y-auto"
        aria-labelledby="gpx-tracks-label"
        data-testid="gpx-tracks"
      >
        {#each tracks as t (t.track_id)}
          <li>
            <label
              class="flex cursor-pointer items-start gap-2 rounded-control border border-line bg-surface-2 p-2 has-[:checked]:border-accent-line has-[:checked]:bg-accent-soft"
            >
              <input
                type="radio"
                name="gpx-track"
                class="mt-0.5 size-6 shrink-0"
                value={t.track_id}
                checked={selected === t.track_id}
                data-testid="gpx-track"
                onchange={() => (selected = t.track_id)}
              />
              <span class="min-w-0 text-meta">
                <span class="block truncate text-body text-fg-1" title={t.file_name}>
                  {t.file_name}
                </span>
                <span class="block text-fg-2 tabular-nums">
                  {formatLocalTime(t.start_utc)} to {formatLocalTime(t.end_utc)}
                </span>
                <span class="block text-fg-2 tabular-nums">
                  {plural(t.n_points, 'point')}{t.device ? `, ${t.device}` : ''}
                </span>
              </span>
            </label>
          </li>
        {/each}
      </ul>
    {/if}
  </div>

  <label class="text-meta text-fg-2">
    Camera clock correction in minutes
    <input
      class="input mt-1 w-full tabular-nums"
      type="number"
      step="1"
      aria-describedby="gpx-clock-help"
      data-testid="gpx-clock"
      bind:value={clockMinutes}
    />
    <span id="gpx-clock-help" class="mt-1 block text-fg-3">
      Minutes to add to the camera's time to get the real time. Leave it at 0 if the clock
      was right.
    </span>
  </label>
</EditDialog>
