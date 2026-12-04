<script lang="ts">
  /**
   * The "Review these" act of the Gallery, Table and Detections views: step through the matching
   * items one by one. With nothing matching there is nothing to review, so it is disabled and
   * says so, and the page's one primary act stays the next step beside the filters.
   */
  import Button from '$components/ui/Button.svelte';

  interface Props {
    total: number;
    testid: string;
    onreview: () => void;
  }
  let { total, testid, onreview }: Props = $props();
</script>

<Button
  variant={total > 0 ? 'primary' : 'secondary'}
  data-testid={testid}
  title="Review these items one by one"
  disabled={total === 0}
  disabledReason="Nothing matches the filters, so there is nothing to review."
  onclick={onreview}
>
  Review these
</Button>
