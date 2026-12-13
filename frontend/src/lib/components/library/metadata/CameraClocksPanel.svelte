<script lang="ts">
  /**
   * The clock of each camera body: a camera whose clock was wrong is set here, once, and its photos line up
   * with the other cameras in the timeline, the events and the stacks. A clock is the server's: the bodies,
   * their segments and every sentence come from `GET {L}/cameras` and the edit answers; this panel holds only
   * the choice of what to edit. Two photos taken at the same moment (one from the camera with the right clock)
   * suggest the offset. The files are never written, and an edit is one operation the toast can undo.
   */
  import Button from '$components/ui/Button.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import PhotoPickDialog from '$components/library/PhotoPickDialog.svelte';
  import type {
    Camera,
    CameraClockResult,
    ClockFromPair,
  } from '$contracts/ts/libraryWire';
  import { scoped } from '$lib/api';
  import { apiErrorText } from '$lib/api_errors';
  import { undoLibraryOperation } from '$lib/api_library';
  import { getCameras, postClockFromPair, putCameraClock } from '$lib/api_libraryCameras';
  import { ownLibraryReader } from '$lib/sharing/ownLibrary';
  import { toastStore } from '$stores/toast.svelte';
  import CameraClockEditor from './CameraClockEditor.svelte';

  type View =
    { phase: 'loading' } | { phase: 'failed'; error: unknown } | { phase: 'ready' };
  type Pick = { step: 'reference' } | { step: 'other'; reference: string };

  let view = $state<View>({ phase: 'loading' });
  let cameras = $state.raw<Camera[]>([]);
  let cursor = $state<string | null>(null);
  let loadingMore = $state(false);
  let moreError = $state<unknown>(null);
  let editing = $state<{ id: string; seconds: number } | null>(null);
  let picking = $state<Pick | null>(null);
  let suggestion = $state<ClockFromPair | null>(null);
  let attempt = $state(0);

  async function load(more: boolean, signal?: AbortSignal): Promise<void> {
    const page = await getCameras(more ? cursor : null, signal);
    cameras = more ? [...cameras, ...page.cameras] : page.cameras;
    cursor = page.next_cursor;
  }

  $effect(() => {
    void attempt;
    const ctrl = new AbortController();
    view = { phase: 'loading' };
    load(false, ctrl.signal).then(
      () => (view = { phase: 'ready' }),
      (error) => {
        if (!ctrl.signal.aborted) view = { phase: 'failed', error };
      },
    );
    return () => ctrl.abort();
  });

  async function more(): Promise<void> {
    loadingMore = true;
    moreError = null;
    try {
      await load(true);
    } catch (e) {
      moreError = e;
    } finally {
      loadingMore = false;
    }
  }

  async function undo(opId: string): Promise<void> {
    try {
      await undoLibraryOperation(opId);
      toastStore.success('Undone. The photos are moving back.');
      attempt++;
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
  }

  function applied(result: CameraClockResult): void {
    editing = null;
    suggestion = null;
    toastStore.push({
      kind: 'success',
      text: `${result.sentence}. The photos, events and stacks are moving.`,
      ttl_ms: 10000,
      ...(result.op_id
        ? { action: { label: 'Undo', run: () => void undo(result.op_id!) } }
        : {}),
    });
    attempt++;
  }

  async function removeClock(camera: Camera): Promise<void> {
    try {
      applied(
        await putCameraClock(camera.camera_id, {
          segments: [],
          expected_revision: camera.revision,
          dry_run: false,
        }),
      );
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
  }

  /** The dialog shows the served refusal when this throws. */
  async function pair(otherId: string): Promise<void> {
    if (picking?.step !== 'other') return;
    suggestion = await postClockFromPair({
      reference_image_id: picking.reference,
      image_id: otherId,
    });
  }

  const reader = $derived(ownLibraryReader({ prefix: scoped() }));
</script>

<Section
  title="Camera clocks"
  description="If a camera's clock was wrong, set how far off it was. Its photos then line up with your other cameras. Your files are never changed."
>
  {#if view.phase === 'loading'}
    <div data-testid="camera-clocks-loading"><Skeleton lines={4} /></div>
  {:else if view.phase === 'failed'}
    <ErrorState
      title="The cameras could not be loaded"
      error={view.error}
      onretry={() => attempt++}
    />
  {:else if cameras.length === 0}
    <EmptyState
      icon="capture-time"
      title="No cameras yet"
      description="Cameras appear here once photos with camera details have been added."
    />
  {:else}
    <div class="mb-3 flex flex-wrap items-center gap-2">
      <Button
        icon="capture-time"
        data-testid="camera-clock-from-pair"
        title="Pick a photo from the camera with the right clock, then one taken at the same moment by the camera to fix"
        onclick={() => {
          suggestion = null;
          picking = { step: 'reference' };
        }}
      >
        Work it out from two photos
      </Button>
    </div>
    {#if suggestion}
      <div
        class="mb-3 flex flex-wrap items-center gap-3 rounded border border-line bg-surface-2 p-3"
        data-testid="camera-clock-suggestion"
      >
        <p class="text-body text-fg-1">{suggestion.sentence}</p>
        <Button
          variant="primary"
          icon="pencil"
          onclick={() => {
            if (suggestion)
              editing = { id: suggestion.camera_id, seconds: suggestion.offset_seconds };
          }}
        >
          Use {suggestion.words}
        </Button>
        <Button variant="ghost" icon="x" onclick={() => (suggestion = null)}>
          Dismiss
        </Button>
      </div>
    {/if}
    <ul class="flex flex-col gap-3" data-testid="camera-clocks">
      {#each cameras as camera (camera.camera_id)}
        <li
          class="flex flex-col gap-2 rounded border border-line bg-surface-1 p-3"
          data-testid="camera-clock-row"
        >
          <div class="flex flex-wrap items-start justify-between gap-2">
            <div class="min-w-0">
              <h3 class="text-body font-semibold text-fg-1">{camera.name}</h3>
              {#if camera.segments.length === 0}
                <p class="text-meta text-fg-3">No change to this camera's clock.</p>
              {:else}
                <ul class="text-meta text-fg-2">
                  {#each camera.segments as s, i (i)}
                    <li>{s.words}</li>
                  {/each}
                </ul>
              {/if}
            </div>
            {#if editing?.id !== camera.camera_id}
              <div class="flex gap-2">
                <Button
                  size="sm"
                  icon="pencil"
                  data-testid="camera-clock-edit"
                  onclick={() => (editing = { id: camera.camera_id, seconds: 0 })}
                >
                  Set clock
                </Button>
                {#if camera.segments.length > 0}
                  <Button
                    size="sm"
                    variant="ghost"
                    icon="rotate-ccw"
                    onclick={() => void removeClock(camera)}
                  >
                    Remove
                  </Button>
                {/if}
              </div>
            {/if}
          </div>
          {#if editing?.id === camera.camera_id}
            <CameraClockEditor
              {camera}
              seconds={editing.seconds}
              ondone={applied}
              oncancel={() => (editing = null)}
            />
          {/if}
        </li>
      {/each}
    </ul>
    {#if cursor}
      <InfiniteFooter
        shown={cameras.length}
        total={0}
        capped={false}
        unknown
        noun="cameras"
        loading={loadingMore}
        error={moreError}
        testid="camera-clocks-more"
        onmore={more}
      />
    {/if}
  {/if}
</Section>

{#if picking?.step === 'reference'}
  <PhotoPickDialog
    label="Pick the photo with the right clock"
    heading="Step 1 of 2: the right clock"
    submitLabel="Use this photo"
    single
    lead="Pick a photo from the camera whose clock is right."
    empty="Your library has no photos to pick."
    read={reader}
    add={async (ids) => {
      picking = { step: 'other', reference: ids[0] };
    }}
    onclose={() => (picking = null)}
  />
{:else if picking?.step === 'other'}
  <PhotoPickDialog
    label="Pick the photo to fix"
    heading="Step 2 of 2: the same moment"
    submitLabel="Compare these two"
    single
    lead="Pick a photo taken at the same moment by the camera to fix."
    empty="Your library has no photos to pick."
    read={reader}
    add={async (ids) => {
      await pair(ids[0]);
      picking = null;
    }}
    onclose={() => (picking = null)}
  />
{/if}
