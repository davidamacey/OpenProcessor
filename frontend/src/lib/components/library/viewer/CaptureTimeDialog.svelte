<script lang="ts">
  /**
   * Change the capture time of one photo or a selection: move it by an amount (a camera whose
   * clock was wrong), set the time on the clock where it was taken, or set the UTC offset.
   * The server's dry run shows what each choice would do before anything is written; Apply
   * records one operation that Undo takes back.
   */
  import { untrack } from 'svelte';
  import EditDialog from '$components/library/viewer/EditDialog.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import type { CaptureTimeRequest } from '$contracts/ts/libraryWire';
  import { postCaptureTime } from '$lib/api_libraryMetadata';
  import { EditSession } from '$lib/library/metadataEdit.svelte';
  import { formatOffset } from '$lib/library/metadataFormat';

  interface Props {
    mediaIds: string[];
    /** The photo's own time (one photo): the starting point of "Set the time". */
    taken?: string | null;
    onclose: () => void;
    /** The edit was written or undone: read the screen again. */
    onchanged: () => void;
  }
  let { mediaIds, taken = null, onclose, onchanged }: Props = $props();

  type Mode = 'shift' | 'set' | 'offset';
  let mode = $state<Mode>('shift');
  let direction = $state<'later' | 'earlier'>('later');
  let days = $state(0);
  let hours = $state(1);
  let minutes = $state(0);
  let setTime = $state(untrack(() => taken?.slice(0, 19) ?? ''));
  let offset = $state(0);
  const session = new EditSession();

  const OFFSETS = Array.from({ length: 27 * 2 + 1 }, (_, i) => (i - 24) * 30).filter(
    (m) => m >= -12 * 60 && m <= 14 * 60,
  );

  const request = $derived.by((): Omit<CaptureTimeRequest, 'dry_run'> | null => {
    const selection = { media_ids: mediaIds, filter: null };
    const none = { shift_minutes: null, set_offset_minutes: null, set_taken_local: null };
    if (mode === 'shift') {
      const amount =
        (Number(days) || 0) * 1440 + (Number(hours) || 0) * 60 + (Number(minutes) || 0);
      return amount > 0
        ? { selection, ...none, shift_minutes: direction === 'later' ? amount : -amount }
        : null;
    }
    if (mode === 'set') {
      if (!setTime) return null;
      // A time picker leaves the seconds off when they are zero; the wire wants them.
      const iso = setTime.length === 16 ? `${setTime}:00` : setTime;
      return { selection, ...none, set_taken_local: iso };
    }
    return { selection, ...none, set_offset_minutes: Number(offset) };
  });

  $effect(() => {
    const req = request;
    untrack(() => {
      if (req) session.schedule((dry) => postCaptureTime({ ...req, dry_run: dry }));
      else session.reset();
    });
    return () => session.reset();
  });

  const IDLE = {
    shift: 'Enter how far to move the time to see what this will change.',
    set: 'Choose a date and time to see what this will change.',
    offset: 'Choose a time zone to see what this will change.',
  } as const;

  async function apply(): Promise<void> {
    const req = request;
    if (!req) return;
    const ok = await session.apply(
      (dry) => postCaptureTime({ ...req, dry_run: dry }),
      (n) => `Capture time changed for ${n}`,
      onchanged,
    );
    if (ok) onclose();
  }
</script>

<EditDialog
  title="Change capture time"
  help="Fix a camera whose clock was wrong, or set when a photo was taken. Nothing is written until you apply."
  {session}
  applyLabel="Change capture time"
  valid={request !== null}
  idleText={IDLE[mode]}
  onapply={() => void apply()}
  {onclose}
>
  <div class="self-start">
    <Segmented
      label="Change the time"
      showLabel
      value={mode}
      size="sm"
      options={[
        { value: 'shift', label: 'Move by an amount' },
        { value: 'set', label: 'Set the time' },
        { value: 'offset', label: 'Set the time zone' },
      ]}
      onchange={(v) => (mode = v as Mode)}
    />
  </div>

  {#if mode === 'shift'}
    <div class="flex flex-col gap-2" data-testid="time-shift">
      <div class="self-start">
        <Segmented
          label="Direction"
          value={direction}
          size="sm"
          options={[
            { value: 'later', label: 'Later' },
            { value: 'earlier', label: 'Earlier' },
          ]}
          onchange={(v) => (direction = v as 'later' | 'earlier')}
        />
      </div>
      <div class="grid grid-cols-3 gap-2">
        <label class="text-meta text-fg-2">
          Days
          <input
            class="input mt-1 w-full tabular-nums"
            type="number"
            min="0"
            bind:value={days}
          />
        </label>
        <label class="text-meta text-fg-2">
          Hours
          <input
            class="input mt-1 w-full tabular-nums"
            type="number"
            min="0"
            bind:value={hours}
          />
        </label>
        <label class="text-meta text-fg-2">
          Minutes
          <input
            class="input mt-1 w-full tabular-nums"
            type="number"
            min="0"
            bind:value={minutes}
          />
        </label>
      </div>
      <p class="text-meta text-fg-3">
        Every selected photo moves by the same amount, so their order stays the same.
      </p>
    </div>
  {:else if mode === 'set'}
    <label class="text-meta text-fg-2" data-testid="time-set">
      Date and time
      <input
        class="input mt-1 w-full tabular-nums"
        type="datetime-local"
        step="1"
        bind:value={setTime}
      />
      <span class="mt-1 block text-fg-3">
        The time on the clock where the photo was taken, with no time zone.
      </span>
    </label>
  {:else}
    <label class="text-meta text-fg-2" data-testid="time-offset">
      Time zone
      <select class="select mt-1 w-full" bind:value={offset}>
        {#each OFFSETS as m (m)}
          <option value={m}>{formatOffset(m)}</option>
        {/each}
      </select>
      <span class="mt-1 block text-fg-3">
        How far the place where the photo was taken is from UTC. The clock time stays the
        same.
      </span>
    </label>
  {/if}
</EditDialog>
