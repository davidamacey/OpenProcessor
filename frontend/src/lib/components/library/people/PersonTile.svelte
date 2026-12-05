<script lang="ts">
  /**
   * One person of the People grid: a round face, the name (or "Unnamed") and the photo count.
   * The tile is a link to the person's page; while people are being selected a press toggles
   * the person instead, and the round check at the top left does too. A hidden person is dimmed
   * and says so.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import type { PersonCard } from '$contracts/ts/libraryWire';
  import FaceImage from '$lib/components/library/people/FaceImage.svelte';
  import { plural } from '$lib/format/plural';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { CHECK_SHOWN_ON_HOVER, checkClass } from '$lib/library/selectCheck';

  interface Props {
    person: PersonCard;
    selected: boolean;
    /** People are being chosen: a press toggles instead of opening. */
    selecting: boolean;
    ontoggle: () => void;
    /** Says how to name this person; drawn on the first unnamed person only, so a row of them is
     *  not a row of the same hint. */
    nameCue?: boolean;
  }
  let { person, selected, selecting, ontoggle, nameCue = false }: Props = $props();

  const path = $derived(
    `/library/people/${encodeURIComponent(person.person_id)}` as const,
  );
  const label = $derived(person.name ?? 'Unnamed person');
  const showCue = $derived(nameCue && person.name === null);

  function press(e: MouseEvent): void {
    if (!selecting && !e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    ontoggle();
  }
</script>

<div class="group relative flex flex-col items-center gap-2" data-testid="person-tile">
  <a
    href={resolve(libraryHref(path) as '/')}
    class="flex w-full flex-col items-center gap-2 rounded-card p-2 hover:bg-surface-1 {person.hidden
      ? 'opacity-60'
      : ''}"
    aria-label="{label}, {plural(person.photo_count, 'photo')}{showCue
      ? ', open to name them'
      : ''}{person.hidden ? ', hidden' : ''}{person.pinned ? ', pinned' : ''}"
    onclick={press}
  >
    <FaceImage
      url={person.cover_url}
      class="aspect-square w-full max-w-40 rounded-full {selected
        ? 'ring-2 ring-accent ring-offset-2 ring-offset-surface-0'
        : ''}"
    />
    <span class="flex w-full min-w-0 flex-col items-center text-center">
      <span
        class="line-clamp-2 w-full text-center text-body font-medium break-words {person.name
          ? 'text-fg-1'
          : 'text-fg-2'}"
        title={label}
      >
        {label}
      </span>
      <span class="text-meta text-fg-2 tabular-nums">
        {plural(person.photo_count, 'photo')}
      </span>
      {#if showCue}
        <span class="mt-0.5 text-meta text-accent-text" data-testid="name-cue">
          Open to name them
        </span>
      {/if}
      {#if person.hidden}
        <span class="mt-0.5 inline-flex items-center gap-1 text-meta text-fg-3">
          <Icon name="eye-off" size={12} />Hidden
        </span>
      {/if}
      {#if person.pinned}
        <span
          class="mt-0.5 inline-flex items-center gap-1 text-meta text-fg-3"
          data-testid="person-pinned"
        >
          <Icon name="pin" size={12} />Pinned
        </span>
      {/if}
    </span>
  </a>
  <button
    type="button"
    class="absolute top-2 left-2 flex size-8 items-center justify-center rounded-full text-white drop-shadow transition-opacity touch:size-11 {selected ||
    selecting
      ? 'opacity-100'
      : CHECK_SHOWN_ON_HOVER}"
    aria-label="Select {label}"
    aria-pressed={selected}
    title={selected ? 'Deselect' : 'Select'}
    data-testid="person-check"
    onclick={ontoggle}
  >
    <Icon
      name={selected ? 'circle-check' : 'circle'}
      size={20}
      class={checkClass(selected)}
    />
  </button>
</div>
