<script lang="ts">
  import { page } from '$app/state';
  import PrintEditor from '$components/library/prints/PrintEditor.svelte';
</script>

{#key page.params.print_id}
  <PrintEditor printId={page.params.print_id ?? ''} />
{/key}
