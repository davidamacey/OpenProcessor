<script lang="ts">
  /**
   * A searchable picker over a list the server pages: an editable combobox with a listbox popup
   * (https://www.w3.org/WAI/ARIA/apg/patterns/combobox/). Typing filters the rows already read; a
   * sentinel at the foot of the listbox reads the next page by itself as the rows are scrolled
   * (`infiniteScroll`), and keeps reading while a filter leaves the listbox short, so there is no
   * button to press. Down opens and moves, Up moves, Enter picks, Escape closes (a second Escape
   * clears the typed words). The first row, `noneLabel`, clears the choice.
   */
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import { infiniteScroll } from '$lib/actions/infiniteScroll';

  export interface ComboOption {
    id: string;
    text: string;
  }
  interface Props {
    label: string;
    options: ComboOption[];
    /** The chosen option's id, or null for none. */
    value: string | null;
    /** What the first row says, and what the box shows while nothing is chosen. */
    noneLabel: string;
    /** What the rows are, plural, for the status lines: "albums". */
    noun: string;
    /** The server has another page. */
    hasMore: boolean;
    loading?: boolean;
    error?: unknown;
    onmore: () => void | Promise<void>;
    onchange: (id: string | null) => void;
    testid?: string;
  }
  let {
    label,
    options,
    value,
    noneLabel,
    noun,
    hasMore,
    loading = false,
    error = null,
    onmore,
    onchange,
    testid,
  }: Props = $props();

  const uid = $props.id();
  const listId = `${uid}-list`;
  let open = $state(false);
  let query = $state('');
  let active = $state(0);
  let input = $state<HTMLInputElement | null>(null);

  const chosenText = $derived(options.find((o) => o.id === value)?.text ?? null);
  const needle = $derived(query.trim().toLowerCase());
  const rows = $derived<ComboOption[]>([
    ...(needle === '' ? [{ id: '', text: noneLabel }] : []),
    ...options.filter((o) => o.text.toLowerCase().includes(needle)),
  ]);
  const shown = $derived(open ? query : (chosenText ?? ''));

  function show(): void {
    open = true;
    active = Math.max(
      0,
      rows.findIndex((r) => r.id === (value ?? '')),
    );
  }
  function close(): void {
    open = false;
    query = '';
  }
  function pick(row: ComboOption): void {
    onchange(row.id === '' ? null : row.id);
    close();
  }
  function onInput(e: Event & { currentTarget: HTMLInputElement }): void {
    query = e.currentTarget.value;
    open = true;
    active = 0;
  }
  function onKeydown(e: KeyboardEvent): void {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      if (!open) show();
      else active = Math.min(active + 1, rows.length - 1);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      if (!open) show();
      else active = Math.max(active - 1, 0);
    } else if (e.key === 'Enter' && open) {
      e.preventDefault();
      const row = rows[active];
      if (row) pick(row);
    } else if (e.key === 'Escape' && (open || query !== '')) {
      // The dialog around this box would close on Escape; the first one only closes the list.
      e.preventDefault();
      e.stopPropagation();
      if (open && query === '') close();
      else query = '';
    }
  }
  $effect(() => {
    if (!open) return;
    document
      .getElementById(`${uid}-row-${active}`)
      ?.scrollIntoView?.({ block: 'nearest' });
  });
</script>

<div class="relative block text-body" data-testid={testid}>
  <label class="mb-1 block text-meta text-fg-2" for="{uid}-input">{label}</label>
  <div class="relative">
    <input
      bind:this={input}
      id="{uid}-input"
      class="input w-full pr-9 touch:min-h-11"
      type="text"
      role="combobox"
      autocomplete="off"
      aria-autocomplete="list"
      aria-expanded={open}
      aria-controls={listId}
      aria-activedescendant={open && rows.length > 0 ? `${uid}-row-${active}` : undefined}
      placeholder={noneLabel}
      value={shown}
      data-testid="{testid}-input"
      onfocus={show}
      onclick={() => !open && show()}
      onblur={close}
      oninput={onInput}
      onkeydown={onKeydown}
    />
    <span
      class="pointer-events-none absolute inset-y-0 right-2 flex items-center text-fg-2"
    >
      <Icon name="chevron-down" size={16} />
    </span>
  </div>
  {#if open}
    <!-- A press on a row must not blur the box first, or the list would close under the pointer. -->
    <ul
      id={listId}
      role="listbox"
      aria-label={label}
      class="scroll-cue-y mt-1 max-h-64 overflow-auto rounded-control border border-line bg-surface-1 py-1"
      onpointerdown={(e) => e.preventDefault()}
      data-testid="{testid}-list"
    >
      {#each rows as row, i (row.id)}
        <!-- Keys act on the input, which keeps focus (aria-activedescendant); a row is only clicked. -->
        <!-- svelte-ignore a11y_click_events_have_key_events -->
        <li
          id="{uid}-row-{i}"
          role="option"
          aria-selected={row.id === (value ?? '')}
          class="flex cursor-pointer items-center gap-2 px-3 py-1.5 touch:min-h-11 {i ===
          active
            ? 'bg-surface-2 text-fg-1'
            : 'text-fg-1'}"
          data-testid="{testid}-option"
          data-id={row.id}
          onclick={() => pick(row)}
          onpointermove={() => (active = i)}
        >
          <span class="flex size-4 shrink-0 items-center justify-center">
            {#if row.id === (value ?? '')}<Icon name="check" size={14} />{/if}
          </span>
          <span class="min-w-0 flex-1 truncate">{row.text}</span>
        </li>
      {/each}
      {#if rows.length === (needle === '' ? 1 : 0) && !hasMore && !loading}
        <li role="presentation" class="px-3 py-2 text-meta text-fg-2">
          No {noun} match.
        </li>
      {/if}
      {#if hasMore || loading || error}
        <li role="presentation" class="px-3 py-1" aria-busy={loading}>
          {#if loading}
            <p role="status" class="flex items-center gap-2 text-meta text-fg-2">
              <Icon name="loader-circle" size={14} class="animate-spin" />
              Loading more {noun}
            </p>
          {/if}
          {#if error}
            <ErrorState
              title="More {noun} did not load"
              error={typeof error === 'string' ? undefined : error}
              message={typeof error === 'string' ? error : undefined}
              onretry={() => void onmore()}
            />
          {/if}
          <div
            use:infiniteScroll={{
              onload: onmore,
              disabled: loading || !!error || !hasMore,
            }}
            aria-hidden="true"
            class="h-px"
          ></div>
        </li>
      {/if}
    </ul>
  {/if}
</div>
