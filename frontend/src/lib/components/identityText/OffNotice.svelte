<script lang="ts">
  /**
   * What every text screen shows while the effective mode is off: the served sentence that no text
   * is stored, and the one next step. It draws no reading and holds none.
   */
  import { onMount } from 'svelte';
  import { resolve } from '$app/paths';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { identityTextWords as words } from '$lib/identityText/wordsStore.svelte';
  import { projectHref } from '$lib/projectPaths';

  onMount(() => void words.ensure());
</script>

{#if words.error}
  <ErrorState
    title="The words did not load"
    message={words.error}
    onretry={() => void words.ensure()}
  />
{:else if !words.ready}
  <Skeleton block class="h-40" />
{:else}
  <EmptyState
    icon="eye-off"
    title={words.offSentence}
    description="This project does not read or keep the text on its objects, so there is nothing to show, search or group."
  >
    {#snippet action()}
      <a
        class="btn btn-primary"
        href={resolve(projectHref('/identity_text/privacy') as '/')}
        data-testid="identity-text-open-privacy"
      >
        Open privacy settings
      </a>
    {/snippet}
  </EmptyState>
{/if}
