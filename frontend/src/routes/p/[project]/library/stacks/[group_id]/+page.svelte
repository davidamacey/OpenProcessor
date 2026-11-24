<script lang="ts">
  import { page } from '$app/state';
  import StackScreen from '$components/library/stacks/StackScreen.svelte';
</script>

{#key page.params.group_id}
  <StackScreen groupId={page.params.group_id ?? ''} />
{/key}
