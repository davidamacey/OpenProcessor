<script lang="ts">
  /**
   * Restores a copy: the point's served summary, then labelled rows (size, how long it takes, what
   * restoring loses, what the person can do meanwhile; every sentence served), and a field that
   * must equal the served confirmation word before the button works. The button is off until
   * the field equals the phrase, so a person is not sent to a refusal; the server compares the
   * text again and its refusal is shown as served. On start the maintenance store takes over the
   * whole app.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { RestorePoint } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { startRestore } from '$lib/api_backup';
  import { formatBytes } from '$lib/format/bytes';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import { maintenance } from '$stores/maintenance.svelte';

  interface Props {
    targetId: string;
    point: RestorePoint;
    onclose: () => void;
  }
  let { targetId, point, onclose }: Props = $props();

  let typed = $state('');
  let busy = $state(false);
  let error = $state<string | null>(null);

  // The date of the list's own format, so the copy has one name on the whole page; the served label
  // is the fallback for a copy that carries no time.
  const title = $derived(
    `Restore the copy of ${point.taken_at ? formatInstant(point.taken_at) : point.label}`,
  );
  const matches = $derived(typed === point.confirm_phrase);
  const reason = $derived(
    maintenance.state.level === 'off'
      ? 'Type the confirmation word to restore.'
      : maintenance.state.message,
  );

  async function start(): Promise<void> {
    if (busy || !matches || maintenance.state.level !== 'off') return;
    busy = true;
    error = null;
    try {
      const job = await startRestore({
        target_id: targetId,
        run_id: point.run_id,
        confirm: typed,
      });
      maintenance.expectRestore(job.id);
      onclose();
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }
</script>

<Modal label={title} onclose={busy ? undefined : onclose} data-testid="restore-dialog">
  <h2 class="mb-1 text-title font-semibold text-fg-1">{title}</h2>
  <p class="mb-3 text-body text-fg-2" data-testid="restore-summary">{point.summary}</p>
  <dl class="mb-3 flex flex-col gap-2 text-body">
    <div class="flex flex-col gap-0.5 sm:flex-row sm:gap-3" data-testid="restore-size">
      <dt class="text-meta text-fg-2 sm:w-40 sm:shrink-0">Size of the copy</dt>
      <dd class="text-fg-1 tabular-nums">{formatBytes(point.size_bytes)}</dd>
    </div>
    {#if point.estimate_minutes != null}
      <div
        class="flex flex-col gap-0.5 sm:flex-row sm:gap-3"
        data-testid="restore-estimate"
      >
        <dt class="text-meta text-fg-2 sm:w-40 sm:shrink-0">How long it takes</dt>
        <dd class="text-fg-1">About {plural(point.estimate_minutes, 'minute')}</dd>
      </div>
    {/if}
    {#if point.lost_by_restoring}
      <div class="flex flex-col gap-0.5 sm:flex-row sm:gap-3" data-testid="restore-lost">
        <dt class="text-meta text-fg-2 sm:w-40 sm:shrink-0">Lost by restoring</dt>
        <dd class="font-semibold text-fg-1">{point.lost_by_restoring}</dd>
      </div>
    {/if}
    {#if point.while_running}
      <div class="flex flex-col gap-0.5 sm:flex-row sm:gap-3" data-testid="restore-while">
        <dt class="text-meta text-fg-2 sm:w-40 sm:shrink-0">While it runs</dt>
        <dd class="text-fg-1">{point.while_running}</dd>
      </div>
    {/if}
  </dl>
  <form
    onsubmit={(e) => {
      e.preventDefault();
      void start();
    }}
  >
    <label class="mb-3 block text-body">
      <span class="mb-1 block text-meta text-fg-2">
        Type <code class="text-fg-1" data-testid="restore-phrase">
          {point.confirm_phrase}
        </code>
        to confirm
      </span>
      <input
        class="input w-full touch:min-h-11"
        type="text"
        autocomplete="off"
        spellcheck="false"
        disabled={busy}
        data-testid="restore-confirm-input"
        bind:value={typed}
      />
    </label>
    {#if error}
      <p class="mb-3 text-body text-danger-text" role="alert" data-testid="restore-error">
        {error}
      </p>
    {/if}
    <div class="flex justify-end gap-2">
      <Button onclick={onclose} disabled={busy} class="touch:min-h-11">Cancel</Button>
      <Button
        type="submit"
        variant="danger"
        icon="rotate-ccw"
        class="touch:min-h-11"
        loading={busy}
        disabled={!matches || maintenance.state.level !== 'off'}
        disabledReason={reason}
        data-testid="restore-start"
      >
        Restore this copy
      </Button>
    </div>
  </form>
</Modal>
