<script lang="ts">
  import { page } from '$app/state';
  import RuleScreen from '$lib/components/library/exclusions/RuleScreen.svelte';
</script>

{#key page.params.ruleId}
  <RuleScreen ruleId={page.params.ruleId!} />
{/key}
