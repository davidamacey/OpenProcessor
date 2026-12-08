<script lang="ts">
  /**
   * The controls of a grid of faces that is chosen from: "Select all loaded" and "Select all N"
   * above it, and once something is chosen the bar with the count and the acts: confirm, not this
   * person, move to another person, and the screen's own (`extra`). The three bulk acts open the
   * counted question (`FaceActDialog`); the screen's own go to `onextra`. The count of "Select all
   * N" is the served total.
   */
  import Button from '$components/ui/Button.svelte';
  import type { FaceCard } from '$contracts/ts/libraryWire';
  import type { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import FaceActDialog from '$lib/components/library/people/FaceActDialog.svelte';
  import type { FaceBulk } from '$lib/components/library/people/faceBulk.svelte';
  import {
    FACES_AT_ONCE,
    type FaceSelection,
  } from '$lib/components/library/people/faceSelection.svelte';
  import { personLabel } from '$lib/components/library/people/peopleActs';
  import SelectionBar, {
    type BarAct,
  } from '$lib/components/library/people/SelectionBar.svelte';
  import { formatTotal, pluralOrUnknown } from '$lib/format/count';
  import { plural } from '$lib/format/plural';

  interface Props {
    list: CursorList<FaceCard>;
    selection: FaceSelection;
    bulk: FaceBulk;
    personId: string;
    name: string | null;
    /** The screen's own acts (split off, use as cover). */
    extra?: BarAct[];
    onextra?: (id: string) => void;
    /** The act of `extra` running now. */
    busy?: string | null;
    testid: string;
  }
  let {
    list,
    selection,
    bulk,
    personId,
    name,
    extra = [],
    onextra,
    busy = null,
    testid,
  }: Props = $props();

  const who = $derived(personLabel(name));
  const more = $derived(list.total > list.items.length || list.nextCursor !== null);
  const wholeReason = $derived(
    list.totalCapped || list.totalUnknown || list.total > FACES_AT_ONCE
      ? `At most ${FACES_AT_ONCE.toLocaleString()} faces at once: select the loaded ones, or fewer.`
      : undefined,
  );
  const blocked = $derived(selection.tooMany ?? undefined);
  const acts = $derived<BarAct[]>([
    {
      id: 'confirm',
      label: `Confirm as ${who}`,
      short: 'Confirm',
      icon: 'circle-check',
      variant: 'primary',
      disabledReason: blocked,
    },
    {
      id: 'reject',
      label: `Not ${who}`,
      short: `Not ${who}`,
      icon: 'circle-x',
      disabledReason: blocked,
    },
    {
      id: 'move',
      label: 'Move to another person',
      icon: 'arrow-right',
      disabledReason: blocked,
    },
    ...extra,
  ]);

  function act(id: string): void {
    if (id === 'confirm' || id === 'reject' || id === 'move') void bulk.open(id);
    else onextra?.(id);
  }
</script>

{#if list.status === 'ready' && list.items.length > 0}
  <div class="mb-3 flex flex-wrap items-center gap-2" data-testid="{testid}-select">
    <Button
      size="sm"
      icon="circle-check"
      class="touch:min-h-11"
      data-testid="{testid}-select-loaded"
      onclick={() => selection.selectLoaded(list.items.map((f) => f.face_id))}
    >
      Select all loaded ({list.items.length.toLocaleString()})
    </Button>
    {#if more}
      <Button
        size="sm"
        icon="circle-check"
        class="touch:min-h-11"
        disabled={wholeReason !== undefined}
        disabledReason={wholeReason}
        data-testid="{testid}-select-all"
        onclick={() => selection.selectAll()}
      >
        Select all {formatTotal(list.total, list.totalCapped, list.totalUnknown)}
      </Button>
    {/if}
    <span class="text-body text-fg-2 tabular-nums">
      {pluralOrUnknown(list.total, list.totalCapped, list.totalUnknown, 'face')}
    </span>
  </div>
{/if}
{#if !selection.empty}
  <SelectionBar
    summary="{plural(selection.count, 'face')} selected"
    ariaLabel="Acts on the selected faces"
    {testid}
    onclear={() => selection.clear()}
    {acts}
    busy={bulk.running ?? busy}
    onact={act}
  />
{/if}
{#if bulk.act}
  <FaceActDialog {bulk} {personId} {name} />
{/if}
