<script lang="ts">
  /**
   * "Remove all rules": the served count of the rules that would go (a dry run), then one
   * confirmation that sends the count back. Photos and files are not changed; what the rules
   * left out comes back.
   */
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { resetExclusions } from '$lib/api_libraryExclusions';
  import { plural } from '$lib/format/plural';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    onclose: () => void;
    onreset: () => void;
  }
  let { onclose, onreset }: Props = $props();

  let count = $state<number | null>(null);
  let phase = $state<'loading' | 'ready' | 'failed'>('loading');
  let reason = $state('');
  let busy = $state(false);
  let failure = $state('');

  async function ask(): Promise<void> {
    phase = 'loading';
    try {
      count = (await resetExclusions({ dry_run: true, confirm_count: null }))
        .n_rules_deleted;
      phase = 'ready';
    } catch (e) {
      reason = apiErrorText(e);
      phase = 'failed';
    }
  }
  onMount(() => void ask());

  async function remove(): Promise<void> {
    if (count === null) return;
    busy = true;
    failure = '';
    try {
      const res = await resetExclusions({ dry_run: false, confirm_count: count });
      toastStore.success(`${plural(res.n_rules_deleted, 'rule')} removed`);
      onreset();
      onclose();
    } catch (e) {
      failure = apiErrorText(e);
    } finally {
      busy = false;
    }
  }
</script>

<ConfirmDialog
  title="Remove all rules"
  confirmLabel={count === null ? 'Remove all rules' : `Remove ${plural(count, 'rule')}`}
  danger
  {busy}
  busyLabel="Removing…"
  confirmDisabled={phase !== 'ready' || count === 0}
  focusConfirm={false}
  onconfirm={() => void remove()}
  oncancel={onclose}
>
  <p>
    Everything the rules left out comes back in your views, memories and projects. Your
    photos and files are not changed. This cannot be undone.
  </p>
  {#if phase === 'loading'}
    <p class="text-fg-3" role="status">Counting…</p>
  {:else if phase === 'failed'}
    <p class="text-danger-text" role="alert" data-testid="reset-error">{reason}</p>
    <Button size="sm" icon="refresh-cw" onclick={() => void ask()}>Try again</Button>
  {:else if count !== null}
    <p class="text-fg-1 tabular-nums" data-testid="reset-count">
      {plural(count, 'rule')} will be removed.
    </p>
  {/if}
  {#if failure}
    <p class="text-danger-text" role="alert" data-testid="reset-failure">{failure}</p>
  {/if}
</ConfirmDialog>
