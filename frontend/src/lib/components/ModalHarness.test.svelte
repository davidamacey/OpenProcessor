<script lang="ts">
  import Modal from './Modal.svelte';

  interface Props {
    onclose?: () => void;
    align?: 'center' | 'top';
    /** A field that takes focus as it mounts, like a name form's input. */
    autofocus?: boolean;
  }
  let { onclose, align, autofocus = false }: Props = $props();

  function focusNow(node: HTMLInputElement): void {
    node.focus();
  }
</script>

<Modal label="Harness dialog" {onclose} {align} data-testid="harness">
  <button type="button" id="first">First</button>
  {#if autofocus}
    <input id="field" aria-label="field" use:focusNow />
  {:else}
    <input id="field" aria-label="field" />
  {/if}
  <button type="button" id="last">Last</button>
</Modal>
