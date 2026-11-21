<script lang="ts">
  /**
   * "Show original" / "Show edited": a button on the viewer's picture, drawn only for a photo
   * that has an edited version. The viewer owns the choice (per photo, never stored); this only
   * says which one is on and asks for the other.
   */
  import Icon from '$components/ui/Icon.svelte';
  import type { PhotoDetail } from '$contracts/ts/libraryWire';
  import { editedFile } from '$components/library/bundles/bundleView';

  interface Props {
    photo: PhotoDetail;
    showOriginal: boolean;
    ontoggle: () => void;
  }
  let { photo, showOriginal, ontoggle }: Props = $props();
</script>

{#if editedFile(photo)}
  <button
    type="button"
    class="absolute top-2 right-2 flex min-h-8 items-center gap-1.5 rounded-full bg-black/60 px-2.5 text-meta text-white hover:bg-black/75 max-md:min-h-11"
    aria-pressed={showOriginal}
    title={showOriginal
      ? 'Back to the edited version of this photo'
      : 'See the photo as it was before it was edited'}
    data-testid="version-toggle"
    onclick={ontoggle}
  >
    <Icon name="edited" size={16} />
    {showOriginal ? 'Show edited' : 'Show original'}
  </button>
{/if}
