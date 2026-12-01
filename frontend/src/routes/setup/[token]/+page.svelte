<script lang="ts">
  /**
   * The setup page of a link: name, email (when the server says it can be edited) and a
   * password, or a passkey. The link is read once; the token is then removed from the address
   * bar and the page sends no referrer, so it travels no further (OWASP ASVS 14.2: no secret in
   * a URL that is logged or sent on). A link that is expired, used or replaced shows the
   * server's sentence.
   */
  import { onMount } from 'svelte';
  import { replaceState } from '$app/navigation';
  import { page } from '$app/state';
  import PublicShell from '$components/account/PublicShell.svelte';
  import SetupForm from '$components/account/SetupForm.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { getSetupInfo, type SetupInfo } from '$lib/api_account';
  import { ApiError, apiErrorText } from '$lib/api_errors';
  import { resolve } from '$app/paths';

  // Read before the address changes; the page keeps it in memory only.
  const token = page.params.token ?? '';

  let info = $state<SetupInfo | null>(null);
  let failure = $state<unknown>(null);
  let attempt = $state(0);

  onMount(() => {
    replaceState(resolve('/setup' as '/'), {});
  });

  $effect(() => {
    void attempt;
    const controller = new AbortController();
    failure = null;
    getSetupInfo(token, controller.signal).then(
      (i) => (info = i),
      (e: unknown) => {
        if (!controller.signal.aborted) failure = e;
      },
    );
    return () => controller.abort();
  });

  // A refusal of the link itself (404 or 410, `setup_link_invalid`) is final; anything else may
  // pass on a retry.
  const linkRefused = $derived(
    failure instanceof ApiError && failure.status >= 400 && failure.status < 500,
  );
</script>

<svelte:head>
  <meta name="referrer" content="no-referrer" />
</svelte:head>

<PublicShell title="Set up your account">
  {#if failure && linkRefused}
    <div class="space-y-4" data-testid="setup-link-refused">
      <p class="text-body text-fg-1">{apiErrorText(failure)}</p>
      <a class="btn" href={resolve('/login')}>Go to sign in</a>
    </div>
  {:else if failure}
    <ErrorState error={failure} onretry={() => attempt++} />
  {:else if !info}
    <Skeleton lines={5} />
  {:else}
    <SetupForm {token} {info} />
  {/if}
</PublicShell>
