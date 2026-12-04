<script lang="ts">
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import CopyId from '$components/ui/CopyId.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import Menu from '$components/ui/Menu.svelte';
  import { adequacyChipClass, adequacyTooltip } from '$lib/adequacy';
  import { focusOnMount } from '$lib/actions/focusOnMount';
  import { formatDay } from '$lib/format/date';
  import type { RegistryClass } from '$lib/types_classes';
  import { classesStore } from '$stores/classes.svelte';

  // The active-class registry table on /classes. Row actions are the page's
  // own handlers; the rename draft is bound back to the page.
  let {
    allClasses,
    activeRows,
    groups,
    busy,
    testHeldOutByClass,
    editingId,
    editName = $bindable(),
    startEdit,
    cancelEdit,
    commitRename,
    changeGroup,
    setHotkey,
    deprecateClassAction,
    mergeInto,
    onadd,
  }: {
    allClasses: RegistryClass[];
    activeRows: RegistryClass[];
    groups: string[];
    busy: boolean;
    testHeldOutByClass: Map<number, number>;
    editingId: number | null;
    editName: string;
    startEdit: (cls: RegistryClass) => void;
    cancelEdit: () => void;
    commitRename: (cls: RegistryClass) => Promise<void>;
    changeGroup: (cls: RegistryClass, newG: string) => Promise<void>;
    setHotkey: (cls: RegistryClass, raw: string) => Promise<void>;
    deprecateClassAction: (cls: RegistryClass) => Promise<void>;
    mergeInto: (classId: number) => void;
    /** Opens the add-class dialog (the empty state's one next step). */
    onadd: () => void;
  } = $props();

  /** The registry's default group value is the word "unknown": a class nobody sorted yet. */
  const groupLabel = (g: string): string => (g === 'unknown' ? 'Not grouped yet' : g);

  /** A zero count is neutral, not a warning: the served tier colours a count only once there is one. */
  const validatedChipClass = (cls: RegistryClass): string =>
    adequacyChipClass((cls.validated_count ?? 0) > 0 ? cls.adequacy : null);

  const columns: Column<RegistryClass>[] = [
    { id: 'name', label: 'Name', value: (c) => c.display_name },
    {
      id: 'group',
      label: 'Group',
      title: 'A label for sorting the class list.',
      value: (c) => groupLabel(c.group ?? ''),
    },
    { id: 'hotkey', label: 'Hotkey' },
    {
      id: 'validated',
      label: 'Validated',
      title:
        'Human-validated objects, including any frozen as test holdout (shown as N in test)',
      numeric: true,
      value: (c) => c.validated_count ?? 0,
    },
    {
      id: 'items',
      label: 'Objects',
      title: 'Objects carrying this class. Not the same as the Total column on Export.',
      numeric: true,
      value: (c) => c.count,
    },
    { id: 'added', label: 'Added', value: (c) => c.added_at },
    { id: 'actions', label: 'Actions', acts: true },
  ];
</script>

{#snippet cell(cls: RegistryClass, col: Column<RegistryClass>)}
  {@const heldOut = testHeldOutByClass.get(cls.id) ?? 0}
  {#if col.id === 'name'}
    {#if editingId === cls.id}
      <input
        type="text"
        bind:value={editName}
        aria-label="New name for {cls.name}"
        class="w-full rounded border border-accent/60 bg-surface-1 px-1.5 py-0.5 text-body focus:outline-none"
        onkeydown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault();
            void commitRename(cls);
          } else if (e.key === 'Escape') {
            e.preventDefault();
            cancelEdit();
          }
        }}
        use:focusOnMount={{ select: true }}
      />
    {:else}
      <span class="inline-flex items-center gap-1">
        <button
          type="button"
          class="inline-flex min-h-6 touch:min-h-11 min-w-6 touch:min-w-11 items-center rounded px-1 py-0.5 text-left hover:bg-surface-2"
          onclick={() => startEdit(cls)}
          title="Click to rename"
        >
          {cls.display_name}
        </button>
        <CopyId what="Class id" value={cls.name} />
      </span>
    {/if}
  {:else if col.id === 'group'}
    <select
      class="min-h-6 touch:min-h-11 rounded border border-line-strong bg-surface-1 px-1.5 py-0.5 text-meta focus:border-accent focus:outline-none"
      aria-label="Group for {cls.display_name}"
      value={cls.group ?? ''}
      onchange={(e) =>
        void changeGroup(cls, (e.currentTarget as HTMLSelectElement).value)}
      disabled={busy}
    >
      {#each groups as g (g)}
        <option value={g}>{groupLabel(g)}</option>
      {/each}
      {#if cls.group && !groups.includes(cls.group)}
        <option value={cls.group}>{groupLabel(cls.group)}</option>
      {/if}
    </select>
  {:else if col.id === 'hotkey'}
    <input
      type="text"
      maxlength="1"
      value={cls.hotkey_letter ?? ''}
      placeholder="—"
      aria-label="Hotkey for {cls.display_name}"
      title="Single char keyboard shortcut for this class. Empty to clear."
      class="min-h-6 touch:min-h-11 w-10 rounded border border-line-strong bg-surface-1 px-1 py-0.5 text-center text-meta focus:border-accent focus:outline-none"
      onchange={(e) => void setHotkey(cls, (e.currentTarget as HTMLInputElement).value)}
      disabled={busy}
    />
  {:else if col.id === 'validated'}
    <span
      class="rounded-md border px-1.5 py-0.5 text-meta tabular-nums {validatedChipClass(
        cls,
      )}"
      title={adequacyTooltip(cls.adequacy, cls.validated_count ?? 0)}
    >
      {cls.validated_count ?? 0}
    </span>
    {#if heldOut > 0}
      <span
        class="ml-1 whitespace-nowrap text-caption text-fg-3"
        data-testid="validated-test-suffix"
      >
        {heldOut} in test
      </span>
    {/if}
  {:else if col.id === 'items'}
    <span class="text-fg-2" data-testid="item-count">{cls.count}</span>
  {:else if col.id === 'added'}
    <span class="text-meta text-fg-3">{formatDay(cls.added_at)}</span>
  {:else if col.id === 'actions'}
    {#if editingId === cls.id}
      <button
        type="button"
        class="btn"
        aria-label="Save the new name of {cls.display_name}"
        onclick={() => void commitRename(cls)}
        disabled={busy}
      >
        Save
      </button>
      <button
        type="button"
        class="btn"
        aria-label="Cancel renaming {cls.display_name}"
        onclick={cancelEdit}
        disabled={busy}
      >
        Cancel
      </button>
    {:else}
      <Menu
        label="More actions for {cls.display_name}"
        triggerIcon="ellipsis"
        align="end"
        triggerClass="btn btn-sm"
        items={[
          {
            id: 'rename',
            label: 'Rename',
            disabled: busy,
            onselect: () => startEdit(cls),
          },
          {
            id: 'merge',
            label: 'Merge into…',
            disabled: busy,
            onselect: () => mergeInto(cls.id),
          },
          {
            id: 'deprecate',
            label: 'Deprecate',
            tone: 'danger',
            disabled: busy,
            onselect: () => void deprecateClassAction(cls),
          },
        ]}
      />
    {/if}
  {/if}
{/snippet}

{#if classesStore.loading && allClasses.length === 0}
  <section class="surface p-6 text-body text-fg-3">Loading classes…</section>
{:else if classesStore.error}
  <section class="surface p-6 text-body text-danger-text">
    API unavailable: {classesStore.error}
  </section>
{:else if allClasses.length === 0}
  <EmptyState
    icon="keyword"
    title="No classes yet"
    description="Add a class, or create them from a detector below."
  >
    {#snippet action()}
      <Button variant="primary" icon="plus" onclick={onadd}>Add class</Button>
    {/snippet}
  </EmptyState>
{:else if activeRows.length === 0}
  <section class="surface p-6 text-body text-fg-3">No classes match this filter.</section>
{:else}
  <section>
    <DataTable
      {columns}
      rows={activeRows}
      rowKey={(c) => String(c.id)}
      rowTestId={(c) => `class-row-${c.id}`}
      label="Classes"
      {cell}
    />
  </section>
{/if}
