<script lang="ts">
  /**
   * Set where one photo or a selection was taken: the latitude and longitude as decimal
   * degrees (pasted from a map is fine) and, if known, the altitude. The server's dry run says
   * what changes; its location policy decides what is kept, and its refusal is shown as served.
   */
  import { untrack } from 'svelte';
  import EditDialog from '$components/library/viewer/EditDialog.svelte';
  import type { LocationRequest } from '$contracts/ts/libraryWire';
  import { postLocation } from '$lib/api_libraryMetadata';
  import { EditSession } from '$lib/library/metadataEdit.svelte';
  import { formatCoordinates, parseCoordinates } from '$lib/library/metadataFormat';

  interface Props {
    mediaIds: string[];
    /** The photo's own position (one photo): where the field starts. */
    from?: { latitude: number; longitude: number } | null;
    onclose: () => void;
    onchanged: () => void;
  }
  let { mediaIds, from = null, onclose, onchanged }: Props = $props();

  let text = $state(
    untrack(() => (from ? formatCoordinates(from.latitude, from.longitude) : '')),
  );
  let altitude = $state('');
  const session = new EditSession();

  const position = $derived(parseCoordinates(text));
  const altitudeValue = $derived(altitude.trim() === '' ? null : Number(altitude));
  const altitudeOk = $derived(altitudeValue === null || Number.isFinite(altitudeValue));
  const request = $derived.by((): Omit<LocationRequest, 'dry_run'> | null =>
    position && altitudeOk
      ? {
          selection: { media_ids: mediaIds, filter: null },
          lat: position.lat,
          lon: position.lon,
          altitude_m: altitudeValue,
        }
      : null,
  );

  $effect(() => {
    const req = request;
    untrack(() => {
      if (req) session.schedule((dry) => postLocation({ ...req, dry_run: dry }));
      else session.reset();
    });
    return () => session.reset();
  });

  async function apply(): Promise<void> {
    const req = request;
    if (!req) return;
    const ok = await session.apply(
      (dry) => postLocation({ ...req, dry_run: dry }),
      (n) => `Location set for ${n}`,
      onchanged,
    );
    if (ok) onclose();
  }
</script>

<EditDialog
  title="Set location"
  help="Say where the photos were taken. Nothing is written until you apply."
  {session}
  applyLabel="Set location"
  valid={request !== null}
  idleText="Enter a latitude and a longitude to see what this will change."
  onapply={() => void apply()}
  {onclose}
>
  <label class="text-meta text-fg-2">
    Latitude and longitude
    <input
      class="input mt-1 w-full tabular-nums"
      type="text"
      inputmode="decimal"
      autocomplete="off"
      placeholder="38.7223, -9.1393"
      aria-invalid={text.trim() !== '' && !position}
      aria-describedby="location-help"
      data-testid="location-input"
      bind:value={text}
    />
  </label>
  <p
    id="location-help"
    class="-mt-2 text-meta {text.trim() !== '' && !position
      ? 'text-danger-text'
      : 'text-fg-3'}"
    data-testid="location-help"
  >
    {text.trim() !== '' && !position
      ? 'Enter a latitude from -90 to 90 and a longitude from -180 to 180, like 38.7223, -9.1393.'
      : 'Decimal degrees, latitude first. You can paste them from a map.'}
  </p>
  <label class="text-meta text-fg-2">
    Altitude in metres (optional)
    <input
      class="input mt-1 w-full tabular-nums"
      type="text"
      inputmode="decimal"
      autocomplete="off"
      aria-invalid={!altitudeOk}
      bind:value={altitude}
    />
  </label>
</EditDialog>
