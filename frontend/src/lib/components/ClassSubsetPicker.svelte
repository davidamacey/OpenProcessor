<script lang="ts">
  import Icon from '$components/ui/Icon.svelte';
  /**
   * Class multi-select with preset chips and live counters.
   *
   * Owns its UI state (search query, expanded/collapsed); the parent
   * binds `selected` (set of class_ids) and `singleCls`.
   */
  import type { RegistryClass } from '$lib/types_classes';
  import type { TestHoldoutStats } from '$lib/types_export';
  import type { ClassSubsetPreset } from '$lib/types_train';
  import {
    excludeLackingData,
    leftOutForLackOfData,
    selectedLackingData,
  } from '$lib/trainClassSelection';

  interface Props {
    classes: RegistryClass[];
    /** Selected class_ids. `null`/empty = "all classes". */
    selected: number[] | null;
    setSelected: (ids: number[] | null) => void;
    singleCls: boolean;
    setSingleCls: (v: boolean) => void;
    presets?: ClassSubsetPreset[];
    /**
     * `GET {API_PREFIX}/test_holdout/stats`, or `null` while it hasn't
     * loaded / isn't available. `validated_count` on a class includes
     * its held-out test crops — training never sees those — so the
     * summary shows the holdout figure served here *alongside*
     * `validated_count`, never subtracted client-side. No holdout data
     * ⇒ just the validated count, same as before this landed.
     */
    holdout?: TestHoldoutStats | null;
  }

  let {
    classes,
    selected,
    setSelected,
    singleCls,
    setSingleCls,
    presets = [],
    holdout = null,
  }: Props = $props();

  let expanded = $state<boolean>(false);

  // V-4: selected classes the server reports as short of data (served
  // `trainable_gap` > 0) — they block preflight. One click drops them.
  const lackingSelected = $derived(selectedLackingData(selected, classes));
  const leftOut = $derived(leftOutForLackOfData(selected, classes));
  function excludeLacking(): void {
    setSelected(excludeLackingData(selected, classes));
  }
  let query = $state<string>('');

  // null/empty selection means "every non-deprecated class". Show that
  // as "All N classes" rather than an empty checkbox list.
  const allClasses = $derived(classes.filter((c) => !c.deprecated));
  const allMode = $derived(selected === null);
  const selectedSet = $derived(new Set(selected ?? []));

  const filtered = $derived.by(() => {
    const q = query.trim().toLowerCase();
    const list = q
      ? allClasses.filter(
          (c) =>
            c.name.toLowerCase().includes(q) || (c.group ?? '').toLowerCase().includes(q),
        )
      : allClasses;
    return [...list].sort((a, b) => (b.validated_count ?? 0) - (a.validated_count ?? 0));
  });

  // Counters use the resolved class list — when `allMode`, that's
  // every non-deprecated class.
  const effectiveIds = $derived.by(() => {
    if (allMode) return allClasses.map((c) => c.id);
    return selected ?? [];
  });
  const totalValidated = $derived.by(() => {
    let n = 0;
    const sel = new Set(effectiveIds);
    for (const c of allClasses) {
      if (sel.has(c.id)) n += c.validated_count ?? 0;
    }
    return n;
  });

  /** Sum of `holdout.by_class[*].doc_count` for the selected classes —
   *  `validated_count` includes these, so showing them side by side
   *  (never subtracted here) tells the operator how many of the
   *  "validated" crops training will actually never see. `null` when
   *  the stats haven't loaded/aren't available — the summary omits the
   *  holdout clause entirely rather than guessing a count. */
  const totalHeldOut = $derived.by(() => {
    if (!holdout) return null;
    const sel = new Set(effectiveIds);
    let n = 0;
    for (const b of holdout.by_class) {
      if (sel.has(b.key)) n += b.doc_count;
    }
    return n;
  });

  function toggle(id: number): void {
    // First click out of "all" mode materialises the explicit list.
    if (allMode) {
      const next = allClasses.map((c) => c.id).filter((x) => x !== id);
      setSelected(next);
      return;
    }
    // eslint-disable-next-line svelte/prefer-svelte-reactivity -- local set mutated then immediately spread into an array and discarded; never stored in reactive state
    const cur = new Set(selected ?? []);
    if (cur.has(id)) cur.delete(id);
    else cur.add(id);
    setSelected([...cur].sort((a, b) => a - b));
  }

  function selectAll(): void {
    setSelected(null);
  }

  function clearAll(): void {
    setSelected([]);
  }

  function applyPreset(p: ClassSubsetPreset): void {
    const sel = p.selector;
    let ids: number[] | null = null;
    if (sel.kind === 'all') {
      ids = null;
    } else if (sel.kind === 'all_except') {
      const exclude = new Set((sel.names ?? []).map((s) => s.toLowerCase()));
      ids = allClasses
        .filter((c) => !exclude.has(c.name.toLowerCase()))
        .map((c) => c.id)
        .sort((a, b) => a - b);
    } else if (sel.kind === 'names') {
      const include = new Set((sel.names ?? []).map((s) => s.toLowerCase()));
      ids = allClasses
        .filter((c) => include.has(c.name.toLowerCase()))
        .map((c) => c.id)
        .sort((a, b) => a - b);
    } else if (sel.kind === 'groups') {
      const groups = new Set((sel.groups ?? []).map((s) => s.toLowerCase()));
      ids = allClasses
        .filter((c) => groups.has((c.group ?? '').toLowerCase()))
        .map((c) => c.id)
        .sort((a, b) => a - b);
    }
    setSelected(ids);
    if (p.single_cls_default != null) {
      setSingleCls(!!p.single_cls_default);
    }
  }

  // Compact summary for the header. Shown whether expanded or not so
  // the user knows their selection without unfolding the picker.
  // `validated_count` counts test-holdout crops too (training never
  // trains on those), so the served holdout total — never subtracted,
  // just shown alongside — is appended whenever it's loaded.
  const holdoutClause = $derived(
    totalHeldOut != null && totalHeldOut > 0
      ? ` (${totalHeldOut.toLocaleString()} held out for test)`
      : '',
  );
  const summary = $derived.by(() => {
    if (allMode) {
      return `All ${allClasses.length} classes · ${totalValidated.toLocaleString()} validated crops${holdoutClause}`;
    }
    const n = selected?.length ?? 0;
    return `${n} class${n === 1 ? '' : 'es'} selected · ${totalValidated.toLocaleString()} validated crops${holdoutClause}`;
  });
</script>

<section class="rounded-md border border-line bg-surface-1">
  <button
    type="button"
    class="flex w-full items-center gap-3 px-3 py-2 text-left text-body hover:bg-surface-2"
    onclick={() => (expanded = !expanded)}
    aria-expanded={expanded}
  >
    <Icon
      name={expanded ? 'chevron-down' : 'chevron-right'}
      size={14}
      class="text-fg-3"
    />
    <span class="font-semibold text-fg-1">Classes to train</span>
    <span class="grow text-meta text-fg-2">{summary}</span>
  </button>

  {#if lackingSelected.length > 0}
    <div
      class="flex flex-wrap items-center gap-2 border-t border-line px-3 py-2 text-meta text-warn-text"
      data-testid="lacking-data-row"
    >
      <span>
        {lackingSelected.length} selected class{lackingSelected.length === 1 ? '' : 'es'}
        {lackingSelected.length === 1 ? 'has' : 'have'} too few trainable crops:
        {lackingSelected.map((c) => c.name).join(', ')}
      </span>
      <button
        type="button"
        class="btn btn-sm"
        data-testid="exclude-lacking"
        onclick={excludeLacking}
      >
        Exclude classes without enough data
      </button>
    </div>
  {/if}

  {#if leftOut.length > 0}
    <p
      class="border-t border-line px-3 py-2 text-meta text-fg-2"
      data-testid="left-out-classes"
    >
      Left out for too few trainable crops: {leftOut
        .map((c) => `${c.name} (${c.trainable}, needs ${c.gap} more)`)
        .join(', ')}.
    </p>
  {/if}

  {#if expanded}
    <div class="border-t border-line p-3">
      <!-- Top row: search + select / clear -->
      <div class="mb-2 flex flex-wrap items-center gap-2">
        <input
          type="search"
          bind:value={query}
          placeholder="Search classes…"
          class="min-w-0 flex-1 rounded-md border border-line-strong bg-surface-0 px-2 py-1.5 text-body text-fg-1 focus:border-accent focus:outline-none"
        />
        <button type="button" class="btn" onclick={selectAll}>Select all</button>
        <button type="button" class="btn" onclick={clearAll}>Clear</button>
      </div>

      <!-- Preset chips -->
      {#if presets.length > 0}
        <div class="mb-3 flex flex-wrap gap-1.5">
          <span class="text-meta text-fg-2 font-semibold">Presets:</span>
          {#each presets as p (p.name)}
            <button
              type="button"
              title={p.description}
              class="rounded-md border border-line-strong bg-surface-0 px-2 py-0.5 text-meta text-fg-1 hover:border-accent hover:bg-accent/10"
              onclick={() => applyPreset(p)}
            >
              {p.label}
            </button>
          {/each}
        </div>
      {/if}

      <!-- Class list -->
      <div class="max-h-72 overflow-auto rounded border border-line bg-surface-0">
        {#if filtered.length === 0}
          <p class="px-3 py-3 text-meta text-fg-3">No classes match.</p>
        {:else}
          <ul class="divide-y divide-line">
            {#each filtered as cls (cls.id)}
              {@const checked = allMode || selectedSet.has(cls.id)}
              <li>
                <label
                  class="flex cursor-pointer items-center gap-2 px-3 py-1.5 text-body hover:bg-surface-1"
                >
                  <input
                    type="checkbox"
                    {checked}
                    onchange={() => toggle(cls.id)}
                    class="h-4 w-4 cursor-pointer accent-accent"
                  />
                  <span class="grow truncate text-fg-1">{cls.name}</span>
                  {#if cls.group}
                    <span class="text-caption text-fg-3">{cls.group}</span>
                  {/if}
                  {#if (cls.trainable_gap ?? 0) > 0}
                    <span
                      class="text-caption text-warn-text tabular-nums"
                      title="Short of the per-class minimum by {cls.trainable_gap} trainable crops (served trainable_gap)"
                    >
                      needs {cls.trainable_gap}
                    </span>
                  {/if}
                  <span class="text-meta text-fg-2 tabular-nums">
                    {(cls.validated_count ?? 0).toLocaleString()}
                  </span>
                </label>
              </li>
            {/each}
          </ul>
        {/if}
      </div>

      <div class="mt-3 flex flex-wrap items-center justify-between gap-3">
        <p class="text-meta text-fg-2">{summary}</p>
        <label class="flex cursor-pointer items-center gap-2 text-meta text-fg-2">
          <input
            type="checkbox"
            checked={singleCls}
            onchange={(e) => setSingleCls((e.currentTarget as HTMLInputElement).checked)}
            class="h-4 w-4 cursor-pointer accent-accent"
          />
          Single-class detector (collapse all to "object")
        </label>
      </div>
    </div>
  {/if}
</section>
