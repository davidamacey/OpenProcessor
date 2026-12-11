<script lang="ts">
  /**
   * A banner for a screen whose feature the processing choice has switched off for new photos.
   * It reads the served effects and shows the server's sentence for the features this screen
   * is about; when none of them is lost, or the choice cannot be read, nothing is drawn. The
   * link goes to the Processing page.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import type { FeatureEffect } from '$contracts/ts/curationWire';
  import { getProcessing } from '$lib/api_processing';
  import { projectHref } from '$lib/projectPaths';

  interface Props {
    /** The `feature` keys of the effects this screen depends on. */
    features: readonly string[];
  }
  let { features }: Props = $props();

  let effects = $state.raw<FeatureEffect[]>([]);

  $effect(() => {
    const ctrl = new AbortController();
    // `getProcessing` throws at once when no project is open; that too leaves no banner.
    Promise.resolve()
      .then(() => getProcessing(ctrl.signal))
      .then(
        (view) => (effects = view.effects),
        () => (effects = []),
      );
    return () => ctrl.abort();
  });

  /** The Processing page's address; none while no project is open (the link is left out). */
  function pageHref(): string | null {
    try {
      return projectHref('/settings/processing');
    } catch {
      return null;
    }
  }

  const lost = $derived(
    effects.filter((e) => features.includes(e.feature) && !e.available && !!e.sentence),
  );
</script>

{#if lost.length > 0}
  <div
    class="flex flex-wrap items-start gap-2 rounded border border-warn-line bg-warn-soft px-3 py-2 text-body text-warn-text"
    role="status"
    data-testid="stage-off-banner"
  >
    <Icon name="triangle-alert" size={16} class="mt-0.5" />
    <div class="min-w-0 flex-1">
      {#each lost as e (e.feature)}
        <p>{e.sentence}</p>
      {/each}
    </div>
    {#if pageHref()}
      <a
        class="text-meta underline"
        href={resolve(pageHref() as '/')}
        data-testid="stage-off-banner-link"
      >
        Change in Processing
      </a>
    {/if}
  </div>
{/if}
