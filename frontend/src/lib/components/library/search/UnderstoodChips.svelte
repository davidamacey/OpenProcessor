<script lang="ts">
  /**
   * What the search understood of a sentence: one chip per thing it found (a person, a place,
   * dates, a camera, a thing), each with its icon, its served label and a remove button, then
   * the words the search uses (`query`) and the served note. A chip with other readings has a menu of them; a
   * chip of the kind `rule` is opened (its label is a button) in the grouped-filter builder.
   * A chip the search only offers (`applied` false: a keyword, an object) is drawn with a dashed
   * outline and its label is a button that applies it as a filter; a meaning has no terms to
   * apply and is drawn as any chip. Delete or Backspace on a focused chip removes it. Every word
   * of a chip is the server's.
   */
  import Chip from '$components/ui/Chip.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { IconName } from '$components/ui/iconRegistry';
  import Menu from '$components/ui/Menu.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { QueryChip, Understood } from '$contracts/ts/libraryWire';
  import { tick } from 'svelte';

  interface Props {
    /** The served reading, or null before there is one. */
    understood: Understood | null;
    /** The words of the busy state while the reading is on its way; null when not busy. */
    busy?: string | null;
    /** The model that read a question (`AskAnswer.model_label`), the mark of its chips. */
    modelLabel?: string | null;
    /** A served sentence beside the one in `understood` (the answer of a question). */
    note?: string | null;
    onremove: (chip: QueryChip) => void;
    /** The person chose another reading of `chip`: the reading's chip id. */
    onpick: (chip: QueryChip, chipId: string) => void;
    /** A rule chip was pressed. */
    onopenrule: (chip: QueryChip) => void;
    /** The person tapped an offered chip: turn it into a filter. */
    onapply: (chip: QueryChip) => void;
  }
  let {
    understood,
    busy = null,
    modelLabel = null,
    note = null,
    onremove,
    onpick,
    onopenrule,
    onapply,
  }: Props = $props();

  const ICON_OF_KIND: Record<string, IconName> = {
    person: 'person',
    place: 'location',
    date: 'calendar',
    camera: 'library',
    album: 'album',
    keyword: 'keyword',
    class: 'scan',
    meaning: 'search',
    rule: 'rules',
    pet: 'things',
    favourite: 'favourite',
    text: 'type',
    media: 'video',
    colour: 'colour',
  };

  // An offered chip with terms is one the person can turn on; a meaning holds only words.
  const offered = (chip: QueryChip): boolean =>
    !chip.applied && Object.values(chip.filter).some((v) => v != null && v !== '');
  const applyName = (chip: QueryChip): string =>
    `Only photos with ${chip.label} — tap to filter`;

  const chips = $derived(understood?.chips ?? []);
  // The words the search really uses (`query`); nothing to say when none are left or when they are the
  // sentence the person typed.
  const words = $derived.by(() => {
    const query = understood?.query?.trim() ?? '';
    return query === '' || query === understood?.sentence.trim() ? null : query;
  });
  const notes = $derived(
    [understood?.note ?? null, note].filter((n): n is string => !!n && n !== ''),
  );

  let list = $state<HTMLUListElement | null>(null);
  // Where focus goes after a chip is removed from the keyboard: the chip now at its place.
  let refocus: number | null = null;

  async function focusAfterRemoval(): Promise<void> {
    if (refocus === null) return;
    const at = refocus;
    refocus = null;
    await tick();
    const rows = list?.querySelectorAll<HTMLElement>('[data-testid=understood-chip]');
    const row = rows?.[Math.min(at, (rows?.length ?? 0) - 1)];
    row?.querySelector<HTMLElement>('button')?.focus();
  }
  // The chips go away while the sentence is read again; focus moves once they are back.
  $effect(() => {
    void chips;
    if (busy) return;
    if (chips.length === 0) refocus = null;
    else void focusAfterRemoval();
  });

  function onkeydown(e: KeyboardEvent, chip: QueryChip, index: number): void {
    if (e.key !== 'Delete' && e.key !== 'Backspace') return;
    // A key inside the readings menu belongs to the menu.
    if ((e.target as HTMLElement).closest('[role=menu]')) return;
    e.preventDefault();
    refocus = index;
    onremove(chip);
  }
</script>

<section aria-label="What was understood" data-testid="understood">
  {#if busy}
    <div
      role="status"
      aria-live="polite"
      class="flex flex-col gap-2"
      data-testid="understood-busy"
    >
      <span class="text-meta text-fg-2">{busy}</span>
      <Skeleton lines={1} class="w-64" />
    </div>
  {:else if chips.length > 0}
    <ul
      bind:this={list}
      class="flex flex-wrap items-center gap-2"
      aria-label="Understood words"
    >
      {#each chips as chip, i (chip.chip_id)}
        <!-- Delete and Backspace are the keyboard form of the remove button inside. -->
        <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
        <li
          data-testid="understood-chip"
          data-kind={chip.kind}
          data-source={chip.source}
          data-applied={chip.applied}
          onkeydown={(e) => onkeydown(e, chip, i)}
        >
          <Chip
            tone={chip.source === 'model'
              ? 'info'
              : offered(chip)
                ? 'suggested'
                : 'accent'}
            icon={ICON_OF_KIND[chip.kind] ?? 'search'}
            title={chip.typed}
          >
            {#if chip.kind === 'rule'}
              <button
                type="button"
                class="max-w-64 truncate underline-offset-2 hover:underline"
                data-testid="understood-rule-open"
                aria-haspopup="dialog"
                onclick={() => onopenrule(chip)}
              >
                {chip.label}
              </button>
            {:else if offered(chip)}
              <button
                type="button"
                class="touch-hit inline-flex min-h-6 max-w-64 items-center gap-1 underline-offset-2 hover:underline"
                aria-label={applyName(chip)}
                title={applyName(chip)}
                data-testid="understood-apply"
                onclick={() => onapply(chip)}
              >
                <span class="truncate">{chip.label}</span>
                <Icon name="funnel" size={12} />
              </button>
            {:else}
              <span class="max-w-64 truncate">{chip.label}</span>
            {/if}
            {#if chip.source === 'model'}
              <span
                class="inline-flex"
                title={modelLabel ?? undefined}
                data-testid="chip-model-mark"
              >
                <Icon name="info" size={12} />
                <span class="sr-only">{modelLabel}</span>
              </span>
            {/if}
            {#if chip.alternatives.length > 0}
              <Menu
                label="Other readings of {chip.label}"
                triggerIcon="chevron-down"
                triggerClass="touch-hit inline-flex size-5 items-center justify-center rounded-chip hover:text-fg-1"
                items={chip.alternatives.map((alt) => ({
                  id: alt.chip_id,
                  label: alt.label,
                  onselect: () => onpick(chip, alt.chip_id),
                }))}
              />
            {/if}
            <button
              type="button"
              class="touch-hit -mr-1 inline-flex size-6 items-center justify-center rounded-chip hover:bg-accent-line/30"
              aria-label="Remove {chip.label}"
              title="Remove {chip.label}"
              data-testid="understood-remove"
              onclick={() => onremove(chip)}
            >
              <Icon name="x" size={12} />
            </button>
          </Chip>
        </li>
      {/each}
    </ul>
  {/if}
  {#if !busy && words}
    <p class="mt-2 text-body text-fg-2" data-testid="understood-words">
      Also searching for: {words}
    </p>
  {/if}
  {#if !busy}
    {#each notes as sentence (sentence)}
      <p
        class="mt-2 flex items-start gap-2 text-body text-fg-2"
        data-testid="understood-note"
      >
        <Icon
          name={understood?.unsure ? 'circle-help' : 'info'}
          size={16}
          class="mt-0.5"
        />
        <span>{sentence}</span>
      </p>
    {/each}
  {/if}
</section>
