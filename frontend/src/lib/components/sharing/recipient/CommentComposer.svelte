<script lang="ts">
  /**
   * Writes one comment. What is typed is sent as plain text; the server's refusal (a comment
   * that is too long, comments turned off) is shown in its own words. The text stays when the
   * send fails, so nothing typed is lost.
   */
  import Button from '$components/ui/Button.svelte';
  import { apiErrorText } from '$lib/api_errors';

  interface Props {
    /** What the field is for, and its accessible name ("Comment on this photo"). */
    label: string;
    onsend: (body: string) => Promise<void>;
  }
  let { label, onsend }: Props = $props();

  let body = $state('');
  let busy = $state(false);
  let error = $state<string | null>(null);
  const fieldId = $props.id();
  const ready = $derived(body.trim() !== '' && !busy);

  async function send(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (!ready) return;
    busy = true;
    error = null;
    try {
      await onsend(body.trim());
      body = '';
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<form class="flex flex-col gap-2" onsubmit={send} data-testid="comment-composer">
  <label class="text-meta font-medium text-fg-2" for={fieldId}>{label}</label>
  <textarea
    id={fieldId}
    class="input min-h-16 w-full resize-y"
    rows="2"
    bind:value={body}
    data-testid="comment-text"></textarea>
  {#if error}
    <p class="text-body text-danger-text" role="alert" data-testid="comment-error">
      {error}
    </p>
  {/if}
  <div class="flex justify-end">
    <Button
      type="submit"
      variant="primary"
      size="sm"
      icon="message-circle"
      loading={busy}
      disabled={!ready}
      data-testid="comment-send"
    >
      Post comment
    </Button>
  </div>
</form>
