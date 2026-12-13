<script lang="ts">
  /**
   * Two to four photos side by side to cull: every pane is a deep-zoom stage. Two modes. Synced:
   * the panes follow one normalized viewport, so a pan or a zoom in one moves them all and the same
   * part of every photo shows. Subject: each pane zooms to its own first target at true size (the
   * same face or subject compared at 100% across the photos), and the panes move on their own.
   * Keys: 1 to 4 focus a pane, `s` switches the mode, the viewer's keys zoom to the next target and
   * back to fit, the library's pick and reject keys mark the focused photo (the library's acts, so
   * each is undoable), Escape closes. The photos, their facts and their targets are served; the
   * view holds no number of its own. Below 768 px the panes stack and swipe.
   */
  import { onMount, type Snippet } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import BackButton from '$components/ui/BackButton.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import ComparePane from '$components/library/compare/ComparePane.svelte';
  import type { StageOverlay } from '$components/library/viewer/DeepZoomStage.svelte';
  import type { CompareMember } from '$contracts/ts/libraryWire';
  import { getCompare } from '$lib/api_libraryCompare';
  import { apiErrorText } from '$lib/api_errors';
  import { plural } from '$lib/format/plural';
  import { ACTS } from '$lib/library/bulkActions';
  import { runAct } from '$lib/library/libraryActs';
  import {
    followed,
    nextTarget,
    type CompareMode,
    type Viewport,
  } from '$lib/library/zoomPan';
  import { keymapStore } from '$stores/keymap.svelte';
  import { normalize } from '$stores/keyboard.svelte';

  interface Props {
    /** Two to four photos, in the order the panes show them. */
    imageIds: readonly string[];
    /** Why each photo ranks where it does (a stack's reasons), by image id. */
    notes?: Readonly<Record<string, readonly string[]>>;
    onclose: () => void;
    /** A mark was written or undone: the opener re-reads what it shows. */
    onchanged?: () => void;
    /** Mounted in every pane's stage overlay (the privacy layer of the viewer). */
    overlay?: Snippet<[StageOverlay, CompareMember]>;
  }
  let { imageIds, notes = {}, onclose, onchanged, overlay }: Props = $props();

  let members = $state.raw<CompareMember[] | null>(null);
  let failure = $state<string | null>(null);
  let mode = $state<CompareMode>('synced');
  let focused = $state(0);
  // The target the panes are zoomed to (-1: none yet); each pane takes it modulo its own count.
  let targetAt = $state(-1);
  // The label of the target is shown from the key that zoomed there until the person moves a photo.
  let chip = $state(false);
  let panes = $state<Array<ComparePane | undefined>>([]);
  let marking = $state(false);

  async function load(signal: AbortSignal): Promise<void> {
    try {
      members = (await getCompare(imageIds, signal)).members;
    } catch (e) {
      if (!signal.aborted) failure = apiErrorText(e);
    }
  }
  onMount(() => {
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  const count = $derived(members?.length ?? imageIds.length);
  const most = $derived(Math.max(0, ...(members ?? []).map((m) => m.focus.length)));

  function targetOf(member: CompareMember): { index: number; label: string } | null {
    if (!chip || targetAt < 0 || member.focus.length === 0) return null;
    const index = targetAt % member.focus.length;
    return { index, label: member.focus[index]!.label };
  }

  function onviewport(from: number, viewport: Viewport): void {
    const peer = followed(viewport, mode);
    if (!peer) return;
    panes.forEach((pane, i) => {
      if (i !== from) pane?.show(peer);
    });
  }

  function zoomToTargets(): void {
    if (!members || most === 0) return;
    targetAt = nextTarget(targetAt, most);
    chip = true;
    if (mode === 'synced') {
      // One pane moves and the others follow its viewport.
      const own = members[focused]?.focus;
      const box = own?.length ? own[targetAt % own.length]!.box : null;
      if (box) panes[focused]?.focus(box as [number, number, number, number]);
      return;
    }
    members.forEach((member, i) => {
      const t = targetOf(member);
      if (t)
        panes[i]?.showFocus(
          member.focus[t.index]!.box as [number, number, number, number],
        );
    });
  }

  function fitAll(): void {
    targetAt = -1;
    chip = false;
    panes.forEach((pane) => pane?.fit());
  }

  function setMode(next: CompareMode): void {
    if (next === mode) return;
    mode = next;
    if (next === 'subject') {
      targetAt = -1;
      chip = true;
      zoomToTargets();
    } else {
      const here = panes[focused]?.current();
      if (here) onviewport(focused, here);
    }
  }

  async function mark(act: 'pick' | 'reject'): Promise<void> {
    const member = members?.[focused];
    if (!member || marking) return;
    marking = true;
    await runAct(
      ACTS[act],
      [{ image_ids: [member.image_id], filter: null, buckets: null }],
      () => onchanged?.(),
    );
    marking = false;
  }

  /** The key belongs to something else: a modifier, a field being typed in, or an edit dialog. */
  function elsewhere(e: KeyboardEvent): boolean {
    if (e.ctrlKey || e.metaKey || e.altKey) return true;
    const t = e.target;
    if (t instanceof HTMLElement && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))
      return true;
    return document.querySelector('[role=dialog][data-dialog=edit]') !== null;
  }

  /** What a key does here: a pane number, the mode, or one of the library's keymap actions. */
  function actionOf(key: string, combo: string): (() => void) | null {
    const digit = Number(key);
    if (Number.isInteger(digit) && digit >= 1 && digit <= count)
      return () => (focused = digit - 1);
    if (combo === 's') return () => setMode(mode === 'synced' ? 'subject' : 'synced');
    const keyed: Array<[string, () => void]> = [
      ['library.viewer_focus', zoomToTargets],
      ['library.viewer_fit', fitAll],
      ['library.pick', () => void mark('pick')],
      ['library.reject', () => void mark('reject')],
    ];
    return keyed.find(([id]) => keymapStore.keysFor(id).includes(combo))?.[1] ?? null;
  }

  function onkeydown(e: KeyboardEvent): void {
    if (!members || elsewhere(e)) return;
    const run = actionOf(e.key, normalize(e));
    if (!run) return;
    run();
    // The compare is on top of a library page that also binds these keys: the keys are the compare's.
    e.preventDefault();
    e.stopImmediatePropagation();
  }

  const GRID = $derived(count === 3 ? 'md:grid-cols-3' : 'md:grid-cols-2');
</script>

<svelte:window onkeydowncapture={onkeydown} />

<Modal
  label="Compare photos"
  {onclose}
  layer="drawer"
  align="start"
  scrim="bg-surface-0"
  panelClass="flex h-full w-full flex-col bg-surface-0"
  data-testid="compare-view"
>
  <div
    class="flex shrink-0 items-center gap-2 border-b border-line bg-surface-1 px-2 py-1.5 md:px-3"
  >
    <BackButton
      label="Back"
      shortcut="Esc"
      onback={onclose}
      data-testid="compare-close"
    />
    <h1 class="min-w-0 flex-1 truncate text-title font-semibold text-fg-1">
      Compare {plural(count, 'photo')}
    </h1>
    <div
      class="flex items-center gap-1"
      role="group"
      aria-label="How the photos follow each other"
    >
      <Button
        variant="ghost"
        size="sm"
        icon="link"
        aria-pressed={mode === 'synced'}
        title="The photos pan and zoom together (S)"
        class={mode === 'synced' ? 'text-info-text' : ''}
        data-testid="compare-synced"
        onclick={() => setMode('synced')}
      >
        Synced
      </Button>
      <Button
        variant="ghost"
        size="sm"
        icon="focus-face"
        aria-pressed={mode === 'subject'}
        title="Each photo shows its own subject at 100% (S)"
        class={mode === 'subject' ? 'text-info-text' : ''}
        data-testid="compare-subject"
        onclick={() => setMode('subject')}
      >
        Subject
      </Button>
    </div>
    <Button
      variant="ghost"
      size="sm"
      icon="maximize"
      aria-label="Fit all"
      title="Fit every photo ({keymapStore.glyph('library.viewer_fit')})"
      onclick={fitAll}
    />
  </div>
  {#if failure}
    <div
      class="flex min-h-0 flex-1 items-center justify-center p-6"
      data-testid="compare-failed"
    >
      <div class="w-full max-w-lg">
        <ErrorState title="These photos could not be compared" message={failure} />
      </div>
    </div>
  {:else if !members}
    <div
      class="grid min-h-0 flex-1 gap-2 p-2 md:grid-cols-2"
      data-testid="compare-loading"
    >
      {#each imageIds as id (id)}
        <Skeleton block class="size-full min-h-40" />
      {/each}
    </div>
  {:else}
    <div
      class="grid min-h-0 flex-1 gap-2 p-2 max-md:flex max-md:snap-x max-md:snap-mandatory max-md:overflow-x-auto {GRID} {count ===
      4
        ? 'md:grid-rows-2'
        : ''}"
      data-testid="compare-grid"
    >
      {#each members as member, i (member.image_id)}
        <ComparePane
          bind:this={panes[i]}
          {member}
          number={i + 1}
          focused={focused === i}
          notes={notes[member.image_id]}
          target={targetOf(member)?.label ?? null}
          onfocus={() => (focused = i)}
          onviewport={(vp) => onviewport(i, vp)}
          ongesture={() => (chip = false)}
          {overlay}
        />
      {/each}
    </div>
  {/if}
</Modal>
