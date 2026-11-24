<script lang="ts">
  /** The two screens of the Curate stacks entry: the stacks, and culling. */
  import Tabs from '$components/ui/Tabs.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';

  let { current }: { current: 'stacks' | 'culling' } = $props();
</script>

<Tabs
  label="Stacks and culling"
  value={current}
  items={[
    { id: 'stacks', label: 'Stacks', href: libraryHref('/library/stacks') },
    { id: 'culling', label: 'Culling', href: libraryHref('/library/stacks/culling') },
  ]}
/>
