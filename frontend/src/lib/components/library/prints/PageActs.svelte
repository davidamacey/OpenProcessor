<script lang="ts">
  /**
   * What can be done with the page being looked at: another layout, a new page after it, a place
   * earlier or later in the document, taking it out. Removing asks once and says how many photos
   * go with the page. Whether an act is allowed (a cover that must stay first, a page range) is
   * the server's answer, shown as sent.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import { plural } from '$lib/format/plural';

  interface Props {
    /** The page's number in the document, from 1. */
    number: number;
    photos: number;
    first: boolean;
    last: boolean;
    busy: boolean;
    onlayout: () => void;
    onadd: () => void;
    onmove: (delta: number) => void;
    onremove: () => void;
  }
  let { number, photos, first, last, busy, onlayout, onadd, onmove, onremove }: Props =
    $props();

  let confirming = $state(false);
</script>

<section
  class="flex flex-wrap gap-2 rounded-card border border-line bg-surface-1 p-3"
  aria-label="Page {number}"
  data-testid="page-acts"
>
  <Button
    icon="layout"
    class="touch:min-h-11"
    disabled={busy}
    onclick={onlayout}
    data-testid="page-layout"
  >
    Change layout
  </Button>
  <Button
    icon="arrow-left"
    class="touch:min-h-11"
    disabled={busy || first}
    disabledReason={first && !busy ? 'This is the first page' : undefined}
    onclick={() => onmove(-1)}
    data-testid="page-earlier"
  >
    Move earlier
  </Button>
  <Button
    icon="arrow-right"
    class="touch:min-h-11"
    disabled={busy || last}
    disabledReason={last && !busy ? 'This is the last page' : undefined}
    onclick={() => onmove(1)}
    data-testid="page-later"
  >
    Move later
  </Button>
  <Button
    icon="plus"
    class="touch:min-h-11"
    disabled={busy}
    onclick={onadd}
    data-testid="page-add"
  >
    Add a page after this one
  </Button>
  <Button
    icon="trash"
    variant="ghost"
    class="touch:min-h-11"
    disabled={busy}
    onclick={() => (confirming = true)}
    data-testid="page-remove"
  >
    Remove page
  </Button>
</section>

{#if confirming}
  <Modal
    label="Remove page {number}"
    onclose={() => (confirming = false)}
    data-testid="remove-dialog"
    panelClass="max-h-full w-full max-w-md overflow-y-auto rounded-modal border border-line bg-surface-3 p-5 shadow-e3"
  >
    <h2 class="mb-1 text-title font-semibold text-fg-1">Remove page {number}?</h2>
    <p class="mb-4 text-body text-fg-2">
      The page and its {plural(photos, 'photo')} are taken out of this document. Your photos
      stay in your library.
    </p>
    <div class="flex flex-wrap justify-end gap-2">
      <Button
        class="touch:min-h-11"
        variant="ghost"
        onclick={() => (confirming = false)}
        data-testid="remove-cancel"
      >
        Cancel
      </Button>
      <Button
        class="touch:min-h-11"
        variant="danger"
        onclick={() => {
          confirming = false;
          onremove();
        }}
        data-testid="remove-confirm"
      >
        Remove page
      </Button>
    </div>
  </Modal>
{/if}
