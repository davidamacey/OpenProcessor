<script lang="ts">
  /**
   * A failed read of the people routes: the "face recognition is off" state when the server
   * refused with `faces_off`, else the ordinary failed state with its retry.
   */
  import ErrorState from '$components/ui/ErrorState.svelte';
  import FacesOffState from '$lib/components/library/people/FacesOffState.svelte';
  import { facesOffMessage } from '$lib/components/library/people/facesOff';

  interface Props {
    title: string;
    error: unknown;
    onretry: () => void;
  }
  let { title, error, onretry }: Props = $props();

  const off = $derived(facesOffMessage(error));
</script>

{#if off !== null}
  <FacesOffState message={off} onpurged={onretry} />
{:else}
  <ErrorState {title} {error} {onretry} />
{/if}
