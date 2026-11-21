<script lang="ts">
  /**
   * The grid of collection cards a list screen shows, with its loading skeleton of the same
   * layout. The cards themselves come in as `children`.
   */
  import type { Snippet } from 'svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';

  interface Props {
    loading?: boolean;
    children?: Snippet;
  }
  let { loading = false, children }: Props = $props();
</script>

<div
  class="grid grid-cols-2 gap-4 px-0 sm:grid-cols-3 lg:grid-cols-5"
  data-testid={loading ? 'collections-loading' : 'collections-grid'}
>
  {#if loading}
    {#each Array.from({ length: 10 }, (_, i) => i) as i (i)}
      <div class="flex flex-col gap-2">
        <Skeleton block class="aspect-[4/3]" />
        <Skeleton lines={1} class="w-2/3" />
      </div>
    {/each}
  {:else}
    {@render children?.()}
  {/if}
</div>
