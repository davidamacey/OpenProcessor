<script lang="ts">
  /**
   * The photos of one text. The group is named by the box that stands for it (`same_text_as`, a
   * crop id and a box id); the text itself is never put in the address.
   */
  import { page } from '$app/state';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import BackButton from '$components/ui/BackButton.svelte';
  import ModeGate from '$components/identityText/ModeGate.svelte';
  import TextPhotos from '$components/identityText/TextPhotos.svelte';
  import { backTo } from '$lib/projectPaths';

  const sameTextAs = $derived(page.url.searchParams.get('same_text_as'));
</script>

<ModeGate>
  <div class="mb-3 flex">
    <BackButton {...backTo('/identity_text')} data-testid="group-back" />
  </div>
  {#if sameTextAs}
    {#key sameTextAs}
      <TextPhotos query={{ sameTextAs }} />
    {/key}
  {:else}
    <EmptyState
      icon="type"
      title="No group chosen"
      description="Open a group from the list to see the photos that carry its text."
    />
  {/if}
</ModeGate>
