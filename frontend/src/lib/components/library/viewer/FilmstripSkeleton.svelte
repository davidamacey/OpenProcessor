<script lang="ts">
  /** The filmstrip while the photo loads: the row of thumbnail boxes it will hold. */
</script>

<div
  role="status"
  aria-label="Loading"
  class="flex animate-pulse gap-2 overflow-hidden"
  data-testid="filmstrip-skeleton"
>
  {#each Array.from({ length: 7 }, (_, i) => i) as i (i)}
    <div class="h-14 w-20 shrink-0 rounded-md bg-surface-2" aria-hidden="true"></div>
  {/each}
</div>
