<script lang="ts">
  /** A mount-point filler for the slot tests: it shows that it was given its props. */
  let props: Record<string, unknown> = $props();
</script>

<span data-testid="slot-probe">{Object.keys(props).join(',')}</span>
