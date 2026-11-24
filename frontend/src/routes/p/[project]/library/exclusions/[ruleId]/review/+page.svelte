<script lang="ts">
  import { page } from '$app/state';
  import ExclusionReview from '$lib/components/library/exclusions/ExclusionReview.svelte';
</script>

{#key page.params.ruleId}
  <ExclusionReview ruleId={page.params.ruleId!} />
{/key}
