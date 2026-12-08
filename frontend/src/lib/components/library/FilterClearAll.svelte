<script lang="ts">
  /** "Clear all" beside the filter chips, shown from two chips on. */
  import Button from '$components/ui/Button.svelte';

  interface Props {
    /** How many filter chips are on. */
    count: number;
    onclear: () => void;
  }
  let { count, onclear }: Props = $props();
</script>

{#if count >= 2}
  <Button
    size="sm"
    variant="ghost"
    icon="x"
    title="Remove every filter"
    data-testid="filter-clear-all"
    onclick={onclear}
  >
    Clear all
  </Button>
{/if}
