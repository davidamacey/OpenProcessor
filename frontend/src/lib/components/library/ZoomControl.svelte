<script lang="ts">
  /**
   * The timeline's zoom: group the photos by year, month or day. The choice is in the address
   * (`zoom`), so it is shared with the link and kept by Back. The keys plus and minus and a
   * pinch do the same.
   */
  import Segmented from '$components/ui/Segmented.svelte';
  import { ZOOMS, type Zoom } from '$lib/library/timelineZoom';

  interface Props {
    zoom: Zoom;
    onchange: (zoom: Zoom) => void;
  }
  let { zoom, onchange }: Props = $props();

  const WORDS: Record<Zoom, { label: string; title: string }> = {
    year: { label: 'Years', title: 'Group photos by year' },
    month: { label: 'Months', title: 'Group photos by month' },
    day: { label: 'Days', title: 'Group photos by day' },
  };
</script>

<div data-testid="timeline-zoom">
  <Segmented
    label="Zoom"
    value={zoom}
    onchange={(v) => onchange(v as Zoom)}
    options={ZOOMS.map((z) => ({ value: z, ...WORDS[z] }))}
  />
</div>
