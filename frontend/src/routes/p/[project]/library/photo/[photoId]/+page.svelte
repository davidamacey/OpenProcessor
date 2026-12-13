<script lang="ts">
  /**
   * One photo of the library, full screen: its picture, its place in the context it was opened
   * from, a filmstrip and the acts of the photo. The arrows, `[` and `]` step through the
   * served context (the address keeps it, so Back and a shared link do too) and Escape returns
   * to the grid with focus on the photo's tile. The keys act on the photo: Favourite, pick,
   * reject, clear the mark, trash; each applies at once and offers Undo. `e` zooms to the next
   * served target (the sharpest face, then the subject) and `0` goes back to fit.
   */
  import { onMount, untrack } from 'svelte';
  import { afterNavigate, goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import CaptureTimeDialog from '$components/library/viewer/CaptureTimeDialog.svelte';
  import GpxUploadDialog from '$components/library/viewer/GpxUploadDialog.svelte';
  import InfoPanel, { type EditKind } from '$components/library/viewer/InfoPanel.svelte';
  import InfoPanelSkeleton from '$components/library/viewer/InfoPanelSkeleton.svelte';
  import KeywordEditor from '$components/library/viewer/KeywordEditor.svelte';
  import LocationDialog from '$components/library/viewer/LocationDialog.svelte';
  import PhotoViewer from '$components/library/viewer/PhotoViewer.svelte';
  import { ACTS } from '$lib/library/bulkActions';
  import { rememberViewing } from '$lib/library/gridAnchor';
  import { runAct, type Act } from '$lib/library/libraryActs';
  import { libraryHref, libraryPathOf } from '$lib/library/libraryUrl';
  import { mediaNoun } from '$lib/library/mediaKind';
  import { PhotoViewerState } from '$lib/library/photoViewerState.svelte';
  import { contextOf, photoHref } from '$lib/library/viewerContext';
  import { focusTileWhenShown } from '$lib/library/viewerFocus';
  import { keyboardStore } from '$stores/keyboard.svelte';

  type PhotoAct = 'favourite' | 'pick' | 'reject' | 'unflag' | 'lock' | 'trash';

  const imageId = $derived(page.params.photoId ?? '');
  const ctx = $derived(contextOf(page.url));
  const viewer = new PhotoViewerState();
  let viewerView = $state<ReturnType<typeof PhotoViewer> | undefined>();
  let busy = $state<string | null>(null);
  /** The edit dialog that is open; while one is, the keys leave the photo alone. */
  let dialog = $state<EditKind | null>(null);

  $effect(() => {
    const id = imageId;
    const where = ctx;
    // `show` reads the viewer's own state; only the address may re-run this.
    untrack(() => void viewer.show(id, where));
  });
  $effect(() => () => viewer.dispose());
  // The grid the viewer closes onto scrolls to the photo shown last, not the one opened.
  $effect(() => {
    if (viewer.activeId) rememberViewing(viewer.activeId);
  });

  // Back returns to the grid only when the viewer was opened from inside the library; a photo
  // opened from a shared link or a new tab goes to the library's front page instead.
  let openedFromLibrary: boolean | null = null;
  afterNavigate(({ from }) => {
    if (openedFromLibrary !== null) return;
    // On a first load or a reload there is no page before this one (`from.url` is null).
    const path = from?.url ? libraryPathOf(from.url.pathname) : null;
    openedFromLibrary = path !== null && !path.startsWith('/library/photo/');
  });

  function close(): void {
    focusTileWhenShown(viewer.detail?.image_id ?? imageId);
    if (openedFromLibrary) history.back();
    else void goto(resolve(libraryHref('/library') as '/'));
  }

  function step(id: string | null): void {
    if (!id) return;
    // The viewer opens the photo at once, so a second key press steps on from it; the address
    // follows (and replaces the entry, so one Back returns to the grid).
    void viewer.show(id, ctx);
    void goto(resolve(photoHref(id, ctx) as '/'), {
      replace: true,
      reset: false,
    });
  }

  // Presses queue, so each one steps on from the photo the one before it opened.
  let stepping: Promise<void> = Promise.resolve();
  function stepToward(side: 'before' | 'after'): void {
    stepping = stepping.then(async () => step(await viewer.neighbourToStep(side)));
  }

  async function act(id: PhotoAct): Promise<void> {
    const photo = viewer.detail;
    if (busy || !photo) return;
    const chosen: Act =
      id === 'favourite' && photo.annotations.favourite ? ACTS.unfavourite : ACTS[id];
    const after = viewer.nextId ?? viewer.previousId;
    busy = id;
    const ok = await runAct(
      chosen,
      [{ image_ids: [photo.image_id], filter: null, buckets: null }],
      () => void viewer.refresh(),
    );
    busy = null;
    // A trashed or locked photo leaves the context: carry on with its neighbour, or close the viewer.
    if (ok && (id === 'trash' || id === 'lock')) {
      viewer.forgetContext();
      if (after) step(after);
      else close();
    }
  }

  onMount(() => {
    keyboardStore.setScope('library');
    // A key pressed on a button of an open dialog is the dialog's, not the photo's.
    const whenFree = (run: () => void) => (): false | void => {
      if (dialog) return false;
      run();
    };
    const offs = [
      keyboardStore.registerAction(
        'library.move_left',
        whenFree(() => stepToward('before')),
        'library',
      ),
      keyboardStore.registerAction(
        'library.move_right',
        whenFree(() => stepToward('after')),
        'library',
      ),
      keyboardStore.registerAction(
        'library.viewer_previous',
        whenFree(() => stepToward('before')),
        'library',
      ),
      keyboardStore.registerAction(
        'library.viewer_next',
        whenFree(() => stepToward('after')),
        'library',
      ),
      keyboardStore.registerAction(
        'library.viewer_focus',
        whenFree(() => viewerView?.focusNext()),
        'library',
      ),
      keyboardStore.registerAction(
        'library.viewer_focus_overlay',
        whenFree(() => void viewerView?.toggleFocusOverlay()),
        'library',
      ),
      keyboardStore.registerAction(
        'library.viewer_fit',
        whenFree(() => viewerView?.fit()),
        'library',
      ),
      ...(['favourite', 'trash', 'pick', 'reject', 'unflag'] as const).map((id) =>
        keyboardStore.registerAction(
          `library.${id}`,
          whenFree(() => void act(id)),
          'library',
        ),
      ),
    ];
    return () => offs.forEach((off) => off());
  });
</script>

<PhotoViewer
  bind:this={viewerView}
  {viewer}
  {busy}
  onclose={close}
  onstep={step}
  onact={(id) => void act(id)}
  onretry={() => void viewer.show(imageId, ctx)}
>
  {#snippet info()}
    {#if viewer.detail}
      <InfoPanel
        photo={viewer.detail}
        onedit={(kind) => (dialog = kind)}
        onchanged={() => void viewer.refresh()}
      />
    {:else if viewer.status === 'failed'}
      <p class="px-4 py-3 text-body text-fg-2" data-testid="info-missing">
        No details while the photo is missing
      </p>
    {:else}
      <InfoPanelSkeleton />
    {/if}
  {/snippet}
</PhotoViewer>

{#if viewer.detail}
  {@const photo = viewer.detail}
  {#if dialog === 'time'}
    <CaptureTimeDialog
      mediaIds={[photo.image_id]}
      taken={photo.capture.taken_local}
      onclose={() => (dialog = null)}
      onchanged={() => void viewer.refresh()}
    />
  {:else if dialog === 'place'}
    <LocationDialog
      mediaIds={[photo.image_id]}
      from={photo.capture.location}
      onclose={() => (dialog = null)}
      onchanged={() => void viewer.refresh()}
    />
  {:else if dialog === 'gpx'}
    <GpxUploadDialog
      mediaIds={[photo.image_id]}
      onclose={() => (dialog = null)}
      onchanged={() => void viewer.refresh()}
    />
  {:else if dialog === 'keywords'}
    <KeywordEditor
      mediaIds={[photo.image_id]}
      current={photo.keywords}
      noun={mediaNoun(photo)}
      onclose={() => (dialog = null)}
      onchanged={() => void viewer.refresh()}
    />
  {/if}
{/if}
