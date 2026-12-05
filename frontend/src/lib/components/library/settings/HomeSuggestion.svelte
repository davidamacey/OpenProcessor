<script lang="ts">
  /**
   * The home place the library inferred from where photos are taken at night, offered while no
   * home is set. One press confirms it (the page saves it as the home place); to choose another
   * place the person uses the picker under it. The place and the date are the server's.
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { PlaceRef } from '$contracts/ts/libraryWire';
  import { formatDay } from '$lib/format/date';

  interface Props {
    place: PlaceRef;
    /** The day the inferred home begins, or null when the library does not say. */
    since: string | null;
    busy: boolean;
    onconfirm: (place: PlaceRef) => void;
  }
  let { place, since, busy, onconfirm }: Props = $props();
</script>

<div
  class="mt-2 flex flex-col gap-2 rounded-card border border-line bg-surface-1 p-3"
  data-testid="home-suggestion"
>
  <p class="flex items-start gap-2 text-body text-fg-1">
    <Icon name="location" size={16} class="mt-0.5 shrink-0 text-fg-3" />
    <span>
      We think home is <strong class="font-semibold">{place.name}</strong>{since
        ? `, since ${formatDay(since)}`
        : ''}.
    </span>
  </p>
  <p class="text-meta text-fg-2">
    Based on where most of your photos are taken at night. If it is not right, pick
    another place below.
  </p>
  <div>
    <Button
      variant="primary"
      icon="check"
      class="touch:min-h-11"
      disabled={busy}
      aria-label="Confirm {place.name} as home"
      data-testid="use-suggested-home"
      onclick={() => onconfirm(place)}
    >
      Confirm
    </Button>
  </div>
</div>
