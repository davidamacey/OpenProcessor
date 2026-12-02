<script lang="ts">
  import PrintEditor from '$components/library/prints/PrintEditor.svelte';
  import type { PageProps } from './$types';

  // The route's own generated params type (this folder's `[print_id]`), not the aggregate of every route's.
  let { params }: PageProps = $props();
</script>

{#key params.print_id}
  <PrintEditor printId={params.print_id} />
{/key}
