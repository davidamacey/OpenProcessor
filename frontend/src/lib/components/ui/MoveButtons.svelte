<script lang="ts">
  /**
   * The two buttons over a tile of a list in the person's own order: one place earlier or later.
   * The tile is the positioned box they sit in.
   */
  import Button from './Button.svelte';

  interface Props {
    /** The tile is at that end of the list: the button toward it is off. */
    first: boolean;
    last: boolean;
    onmove: (step: -1 | 1) => void;
  }
  let { first, last, onmove }: Props = $props();
</script>

<div class="absolute top-1 right-1 flex gap-1">
  <Button
    size="sm"
    icon="chevron-left"
    aria-label="Move earlier"
    disabled={first}
    onclick={() => onmove(-1)}
    data-testid="move-earlier"
  />
  <Button
    size="sm"
    icon="chevron-right"
    aria-label="Move later"
    disabled={last}
    onclick={() => onmove(1)}
    data-testid="move-later"
  />
</div>
