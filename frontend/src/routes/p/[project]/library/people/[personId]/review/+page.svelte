<script lang="ts">
  import { page } from '$app/state';
  import SuggestionReview from '$lib/components/library/people/SuggestionReview.svelte';
</script>

{#key page.params.personId}
  <SuggestionReview personId={page.params.personId!} />
{/key}
