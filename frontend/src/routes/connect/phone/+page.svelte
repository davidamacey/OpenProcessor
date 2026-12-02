<script lang="ts">
  import ConnectDevicePage from '$lib/components/library/phones/ConnectDevicePage.svelte';
  import type { PageData } from './$types';

  let { data }: { data: PageData } = $props();
</script>

<ConnectDevicePage params={data.params} complete={data.complete} />
