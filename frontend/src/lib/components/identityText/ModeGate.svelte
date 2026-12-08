<script lang="ts">
  /**
   * Reads the privacy mode and draws its content only while text is on. While the effective mode
   * is off the page shows that nothing is stored, and nothing a screen kept from an earlier
   * answer is drawn.
   */
  import { onMount, type Snippet } from 'svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import OffNotice from './OffNotice.svelte';
  import { createPolicyController } from '$lib/identityText/policyController.svelte';

  let { children }: { children: Snippet } = $props();

  const policy = createPolicyController();
  onMount(() => {
    void policy.load();
    return () => policy.dispose();
  });
</script>

{#if policy.error}
  <ErrorState
    title="The privacy setting did not load"
    message={policy.error}
    onretry={() => void policy.load()}
  />
{:else if !policy.policy}
  <Skeleton block class="h-40" />
{:else if policy.policy.effective_mode === 'off'}
  <OffNotice />
{:else}
  {@render children()}
{/if}
