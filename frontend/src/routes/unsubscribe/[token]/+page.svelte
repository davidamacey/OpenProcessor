<script lang="ts">
  /**
   * The page an email's "stop these emails" link opens. It shows what the link switches off and
   * switches it off on one press of the button; opening the page changes nothing (mail scanners
   * fetch links). The token is read once, then removed from the address bar, and the page sends no
   * referrer, as the setup page does.
   */
  import { onMount } from 'svelte';
  import { replaceState } from '$app/navigation';
  import { page } from '$app/state';
  import { resolve } from '$app/paths';
  import PublicShell from '$components/account/PublicShell.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { ApiError, apiErrorText } from '$lib/api_errors';
  import { getUnsubscribe, postUnsubscribe } from '$lib/api_sharing';
  import type { UnsubscribeView } from '$contracts/ts/libraryWire';

  const token = page.params.token ?? '';

  let view = $state<UnsubscribeView | null>(null);
  let failure = $state<unknown>(null);
  let attempt = $state(0);
  let busy = $state(false);
  let done = $state(false);
  let postFailed = $state(false);

  onMount(() => {
    replaceState(resolve('/unsubscribe' as '/'), {});
  });

  $effect(() => {
    void attempt;
    const controller = new AbortController();
    failure = null;
    getUnsubscribe(token, controller.signal).then(
      (v) => (view = v),
      (e: unknown) => {
        if (!controller.signal.aborted) failure = e;
      },
    );
    return () => controller.abort();
  });

  const linkRefused = $derived(
    failure instanceof ApiError && failure.status >= 400 && failure.status < 500,
  );

  async function confirm(): Promise<void> {
    busy = true;
    postFailed = false;
    try {
      await postUnsubscribe(token);
      done = true;
    } catch {
      postFailed = true;
    } finally {
      busy = false;
    }
  }
</script>

<svelte:head>
  <meta name="referrer" content="no-referrer" />
</svelte:head>

<PublicShell title="Stop these emails">
  {#if failure && linkRefused}
    <p class="text-body text-fg-1" data-testid="unsubscribe-refused">
      {apiErrorText(failure)}
    </p>
  {:else if failure}
    <ErrorState error={failure} onretry={() => attempt++} />
  {:else if !view}
    <Skeleton lines={3} />
  {:else if done}
    <p class="text-body text-fg-1" data-testid="unsubscribe-done">
      Done. You will not get emails about this any more.
    </p>
  {:else}
    <div class="space-y-4">
      <p class="text-body text-fg-1">{view.sentence}</p>
      {#if postFailed}
        <p class="text-body text-danger" role="alert" data-testid="unsubscribe-failed">
          That did not work. Nothing was changed; try again.
        </p>
      {/if}
      <button
        type="button"
        class="btn btn-primary"
        data-testid="unsubscribe-confirm"
        disabled={busy}
        onclick={confirm}
      >
        Stop these emails
      </button>
    </div>
  {/if}
</PublicShell>
