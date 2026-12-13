<script lang="ts">
  /**
   * Reads the privacy settings and draws its content only while text is on. While the effective mode
   * is off the page shows that nothing is stored, and nothing a screen kept from an earlier
   * answer is drawn.
   */
  import { onMount, type Snippet } from 'svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import OffNotice from './OffNotice.svelte';
  import { createPrivacyController } from '$lib/privacy/privacyController.svelte';

  let { children }: { children: Snippet } = $props();

  const privacy = createPrivacyController();
  onMount(() => {
    void privacy.load();
    return () => privacy.dispose();
  });
</script>

{#if privacy.error}
  <ErrorState
    title="The privacy setting did not load"
    message={privacy.error}
    onretry={() => void privacy.load()}
  />
{:else if !privacy.settings}
  <Skeleton block class="h-40" />
{:else if privacy.settings.effective_mode === 'off'}
  <OffNotice />
{:else}
  {@render children()}
{/if}
