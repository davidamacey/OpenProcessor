<script lang="ts">
  /**
   * The bar of acts on the library selection, shown only while something is selected: how many
   * photos, Favourite and Trash, the More menu from `bulkActions.ts` (other lanes append theirs
   * there) and Clear. At 430 px it sits at the bottom of the screen in one row: 44 px buttons
   * that show their icon, their words in the accessible name and the tooltip.
   * The `workspace/BulkBar.svelte` pattern; every act applies at once and offers Undo.
   */
  import Button from '$components/ui/Button.svelte';
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
  import {
    MAKE_PRINT_LABEL,
    openPrintCreate,
    printSource,
  } from '$components/library/prints/openPrintCreate';
  import { openZipExport } from '$components/library/exports/openZip';
  import {
    ANALYSE_WITH_LABEL,
    openAnalyseWith,
  } from '$components/library/video/openAnalyseWith';
  import { ACT_LABELS, ACTS, BULK_ACTIONS } from '$lib/library/bulkActions';
  import type { Act } from '$lib/library/libraryActs';
  import type { LibrarySelection as WireSelection } from '$contracts/ts/libraryWire';
  import type { LibrarySelection } from '$lib/library/librarySelection.svelte';
  import { plural } from '$lib/format/plural';
  import { reserveBarSpace } from '$lib/library/barClearance.svelte';
  import { keymapStore } from '$stores/keymap.svelte';

  interface Props {
    selection: LibrarySelection;
    /** The act running now (its button is busy, the others wait); null when none. */
    busy: string | null;
    /** Runs an act on the selection. */
    onact: (id: string, act: Act) => void;
    /** The selection as the parts the server takes, for an entry that opens a dialog on it. */
    parts: () => WireSelection[];
  }
  let { selection, busy, onact, parts }: Props = $props();

  // The print source and the analyse request hold one selection; one over 5,000 single photos comes as several parts.
  const single = $derived(parts().length === 1);
  const more = $derived<MenuItem[]>([
    ...BULK_ACTIONS.map((a) => ({
      id: a.id,
      label: a.label,
      icon: a.icon,
      disabled: busy !== null,
      testid: `bulk-${a.id}`,
      onselect: () => (a.act ? onact(a.id, a.act) : a.open?.(parts())),
    })),
    {
      id: 'zip',
      label: 'Download as zip',
      icon: 'download' as const,
      disabled: busy !== null,
      testid: 'bulk-zip',
      onselect: () => openZipExport(parts()),
    },
    {
      id: 'analyse',
      label: single ? ANALYSE_WITH_LABEL : `${ANALYSE_WITH_LABEL} (choose fewer photos)`,
      icon: 'refresh-cw' as const,
      disabled: busy !== null || !single,
      testid: 'bulk-analyse',
      onselect: () => {
        const [only] = parts();
        if (only && single) openAnalyseWith(only);
      },
    },
    {
      id: 'print',
      label: single ? MAKE_PRINT_LABEL : `${MAKE_PRINT_LABEL} (choose fewer photos)`,
      icon: 'prints' as const,
      disabled: busy !== null || !single,
      testid: 'bulk-print',
      onselect: () => {
        const [only] = parts();
        if (only && single)
          openPrintCreate(
            printSource({ selection: only }),
            `These ${plural(selection.count, 'photo')}`,
          );
      },
    },
  ]);
</script>

{#if !selection.empty}
  <div
    class="flex flex-wrap items-center gap-2 md:pointer-events-auto md:h-full border-b border-line bg-surface-1 px-4 py-2 md:px-gutter max-md:fixed max-md:inset-x-0 max-md:bottom-0 max-md:z-40 max-md:border-t max-md:border-b-0 max-md:shadow-e3"
    role="toolbar"
    aria-label="Acts on the selected photos"
    data-testid="library-bulk-bar"
    use:reserveBarSpace
  >
    <Button
      variant="ghost"
      icon="x"
      aria-label="Clear the selection"
      title="Clear the selection ({keymapStore.glyph('library.escape')})"
      class="touch:min-h-11"
      onclick={() => selection.clear()}
    />
    <span
      class="text-body text-fg-1 tabular-nums"
      aria-live="polite"
      data-testid="bulk-count"
    >
      {plural(selection.count, 'photo')} selected
    </span>
    <span class="grow"></span>
    <Button
      icon="favourite"
      aria-label={ACT_LABELS.favourite}
      loading={busy === 'favourite'}
      disabled={busy !== null}
      title="{ACT_LABELS.favourite} ({keymapStore.glyph('library.favourite')})"
      class="touch:min-h-11"
      data-testid="bulk-favourite"
      onclick={() => onact('favourite', ACTS.favourite)}
    >
      <span class="hidden md:inline">{ACT_LABELS.favourite}</span>
    </Button>
    <Button
      icon="trash"
      aria-label={ACT_LABELS.trash}
      loading={busy === 'trash'}
      disabled={busy !== null}
      title="{ACT_LABELS.trash} ({keymapStore.glyph('library.trash')})"
      class="touch:min-h-11"
      data-testid="bulk-trash"
      onclick={() => onact('trash', ACTS.trash)}
    >
      <span class="hidden md:inline">{ACT_LABELS.trash}</span>
    </Button>
    <Menu
      label="More"
      items={more}
      align="end"
      triggerClass="btn touch:min-h-11"
      triggerTestid="bulk-more"
    />
  </div>
{/if}
