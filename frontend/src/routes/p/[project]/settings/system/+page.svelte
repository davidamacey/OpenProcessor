<script lang="ts">
  import SystemStatus from '$components/settings/SystemStatus.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import { keyboardStore } from '$stores/keyboard.svelte';

  $effect(() => {
    keyboardStore.setScope('settings');
  });
</script>

<PageHeader
  title="System status"
  description="Whether the API and the services it needs are answering. The top bar says so only when something is wrong."
/>
<SystemStatus />
