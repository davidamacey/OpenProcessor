<script lang="ts">
  /**
   * Restores a copy: the point's served summary, how long it takes and what would be lost since
   * it, and a field that must equal the served confirmation phrase before the button works. The
   * button is off until the field equals the phrase, so a person is not sent to a refusal; the
   * server compares the text again and its refusal is shown as served. On start the maintenance
   * store takes over the whole app.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { RestorePoint } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { startRestore } from '$lib/api_backup';
  import { formatBytes } from '$lib/format/bytes';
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

  const matches = $derived(typed === point.confirm_phrase);
  const reason = $derived(
    maintenance.state.level === 'off'
      ? 'Type the confirmation exactly as shown to restore.'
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

<Modal
  label={`Restore ${point.label}`}
  onclose={busy ? undefined : onclose}
  data-testid="restore-dialog"
>
  <h2 class="mb-1 text-title font-semibold text-fg-1">Restore {point.label}</h2>
  <p class="mb-3 text-body text-fg-2" data-testid="restore-summary">{point.summary}</p>
  <ul class="mb-3 flex flex-col gap-1 text-body text-fg-1">
    <li>
      Size of the copy: <span class="tabular-nums">{formatBytes(point.size_bytes)}</span>
    </li>
    {#if point.estimate_minutes != null}
      <li data-testid="restore-estimate">
        About {plural(point.estimate_minutes, 'minute')}
      </li>
    {/if}
    {#if point.changes_since}
      <li data-testid="restore-changes">{point.changes_since}</li>
    {/if}
  </ul>
  <form
    onsubmit={(e) => {
      e.preventDefault();
      void start();
    }}
  >
    <label class="mb-3 block text-body">
      <span class="mb-1 block text-meta text-fg-2">
        Type <strong class="text-fg-1" data-testid="restore-phrase">
          {point.confirm_phrase}
        </strong> to confirm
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
