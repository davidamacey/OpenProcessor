<script lang="ts">
  /**
   * The form that sets the clock of one camera: how far its clock is off (later or earlier, in hours,
   * minutes and seconds), a preview of what that reaches, and Apply. The preview and every sentence are
   * the server's (`dry_run` answers `reach` and `sentence`); this form only turns the three numbers into
   * the seconds the route takes. Setting the clock replaces the whole clock of the camera.
   */
  import Button from '$components/ui/Button.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import type { Camera, CameraClockResult } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { putCameraClock } from '$lib/api_libraryCameras';

  interface Props {
    camera: Camera;
    /** The offset to start from, in seconds (a pair of photos suggests one); 0 starts empty. */
    seconds?: number;
    ondone: (result: CameraClockResult) => void;
    oncancel: () => void;
  }
  let { camera, seconds = 0, ondone, oncancel }: Props = $props();

  const start = (() => seconds)();
  let direction = $state(start < 0 ? 'earlier' : 'later');
  let hours = $state(Math.floor(Math.abs(start) / 3600));
  let minutes = $state(Math.floor((Math.abs(start) % 3600) / 60));
  let secs = $state(Math.abs(start) % 60);
  let preview = $state<CameraClockResult | null>(null);
  let busy = $state(false);
  let error = $state<string | null>(null);
  const id = $props.id();

  const offset = $derived(
    (direction === 'earlier' ? -1 : 1) *
      (Math.max(0, hours || 0) * 3600 +
        Math.max(0, minutes || 0) * 60 +
        Math.max(0, secs || 0)),
  );

  function edit(dryRun: boolean) {
    return {
      segments:
        offset === 0 ? [] : [{ raw_from: null, raw_to: null, offset_seconds: offset }],
      expected_revision: camera.revision,
      dry_run: dryRun,
    };
  }

  async function run(dryRun: boolean): Promise<void> {
    busy = true;
    error = null;
    try {
      const result = await putCameraClock(camera.camera_id, edit(dryRun));
      if (dryRun) preview = result;
      else ondone(result);
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }

  // A changed offset is no longer what the preview counted.
  $effect(() => {
    void offset;
    preview = null;
  });
</script>

<form
  class="flex flex-col gap-3 rounded border border-line bg-surface-2 p-3"
  data-testid="camera-clock-editor"
  onsubmit={(e) => {
    e.preventDefault();
    void run(true);
  }}
>
  <Segmented
    label="Direction"
    size="sm"
    value={direction}
    onchange={(v) => (direction = v)}
    options={[
      { value: 'later', label: 'Clock is behind: move later', icon: 'arrow-right' },
      { value: 'earlier', label: 'Clock is ahead: move earlier', icon: 'arrow-left' },
    ]}
  />
  <div class="flex flex-wrap items-end gap-3">
    <label class="flex flex-col gap-1 text-meta text-fg-2" for="{id}-h">
      Hours
      <input
        id="{id}-h"
        class="input w-20"
        type="number"
        min="0"
        max="8784"
        bind:value={hours}
      />
    </label>
    <label class="flex flex-col gap-1 text-meta text-fg-2" for="{id}-m">
      Minutes
      <input
        id="{id}-m"
        class="input w-20"
        type="number"
        min="0"
        max="59"
        bind:value={minutes}
      />
    </label>
    <label class="flex flex-col gap-1 text-meta text-fg-2" for="{id}-s">
      Seconds
      <input
        id="{id}-s"
        class="input w-20"
        type="number"
        min="0"
        max="59"
        bind:value={secs}
      />
    </label>
    <Button
      type="submit"
      icon="eye"
      loading={busy && !preview}
      data-testid="camera-clock-preview"
    >
      Preview
    </Button>
  </div>
  {#if preview}
    <p class="text-body text-fg-1" data-testid="camera-clock-reach">
      {preview.sentence}. {preview.reach}
    </p>
  {/if}
  {#if error}
    <p class="text-body text-danger" role="alert" data-testid="camera-clock-error">
      {error}
    </p>
  {/if}
  <div class="flex gap-2">
    <Button
      variant="primary"
      icon="check"
      loading={busy && !!preview}
      disabled={!preview}
      title={preview ? undefined : 'Preview what the clock reaches first'}
      data-testid="camera-clock-apply"
      onclick={() => void run(false)}
    >
      Apply
    </Button>
    <Button variant="ghost" icon="x" onclick={oncancel}>Cancel</Button>
  </div>
</form>
