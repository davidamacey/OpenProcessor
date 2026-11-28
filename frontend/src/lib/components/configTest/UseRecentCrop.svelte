<script lang="ts">
  /**
   * Fills a test panel's crop field without the person typing an internal id: it reads the
   * first crops the project serves and hands their ids to the panel. A read that fails shows
   * its own sentence beside the button.
   */
  import Button from '$components/ui/Button.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { getCrops } from '$lib/api_cropRead';

  interface Props {
    /** How many crops to pick: one for a single-crop panel. */
    count?: number;
    onpick: (cropIds: string[]) => void;
  }
  let { count = 1, onpick }: Props = $props();

  let busy = $state(false);
  let message = $state<string | null>(null);

  async function pick(): Promise<void> {
    busy = true;
    message = null;
    try {
      const page = await getCrops({ limit: count });
      if (page.items.length === 0) message = 'This project has no crops yet.';
      else onpick(page.items.map((c) => c.id));
    } catch (e) {
      message = apiErrorText(e);
    } finally {
      busy = false;
    }
  }
</script>

<span class="flex flex-wrap items-center gap-2">
  <Button
    size="sm"
    loading={busy}
    onclick={() => void pick()}
    data-testid="use-recent-crop"
  >
    {count === 1 ? 'Use a recent crop' : 'Use some recent crops'}
  </Button>
  {#if message}<span
      class="text-meta text-danger-text"
      data-testid="use-recent-crop-error"
    >
      {message}
    </span>{/if}
</span>
