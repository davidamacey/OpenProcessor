<script lang="ts">
  /**
   * The sign-in page. Which ways in exist, their button words and the reason a way is off all
   * come from `GET /auth/status`; a server that has not been set up shows the served sentence
   * that names the command, and nothing to type into.
   */
  import { page } from '$app/state';
  import PasswordSignInForm from '$components/account/PasswordSignInForm.svelte';
  import PublicShell from '$components/account/PublicShell.svelte';
  import {
    authenticate,
    CeremonyCancelled,
    passkeysSupported,
  } from '$components/account/passkeyCeremony';
  import { safeReturnTo } from '$components/account/safeReturn';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { navigateAway } from '$lib/api';
  import {
    getAuthStatus,
    login,
    oidcStartHref,
    passkeySignInOptions,
    passkeySignInVerify,
    type AuthMethodOffer,
    type AuthStatus,
  } from '$lib/api_account';
  import { ApiError, apiErrorText } from '$lib/api_errors';

  let status = $state<AuthStatus | null>(null);
  let loadError = $state<unknown>(null);
  let busy = $state(false);
  let error = $state<string | null>(null);
  let attempt = $state(0);

  const returnTo = safeReturnTo(page.url.searchParams.get('return_to'));
  const arrivedWith = $derived(
    status?.messages[page.url.searchParams.get('error') ?? ''] ?? null,
  );

  $effect(() => {
    void attempt;
    const controller = new AbortController();
    loadError = null;
    getAuthStatus(controller.signal).then(
      (s) => (status = s),
      (e: unknown) => {
        if (!controller.signal.aborted) loadError = e;
      },
    );
    return () => controller.abort();
  });

  const offer = (id: AuthMethodOffer['method']): AuthMethodOffer | undefined =>
    status?.methods.find((m) => m.method === id);

  async function withPassword(email: string, password: string): Promise<void> {
    busy = true;
    error = null;
    try {
      await login({ email, password });
      navigateAway(returnTo);
    } catch (e) {
      error = apiErrorText(e);
      busy = false;
    }
  }

  async function withPasskey(o: AuthMethodOffer): Promise<void> {
    busy = true;
    error = null;
    try {
      const served = await passkeySignInOptions();
      const credential = await authenticate(served);
      await passkeySignInVerify({ flow_id: served.flow_id, credential });
      navigateAway(returnTo);
    } catch (e) {
      if (!(e instanceof CeremonyCancelled)) {
        error = e instanceof ApiError ? apiErrorText(e) : o.failure_message;
      }
      busy = false;
    }
  }
</script>

<PublicShell title="Sign in">
  {#if loadError}
    <ErrorState error={loadError} onretry={() => attempt++} />
  {:else if !status}
    <Skeleton lines={4} />
  {:else if status.setup_required}
    <p class="text-body text-fg-1" data-testid="setup-required">
      {status.setup_message}
    </p>
  {:else}
    <div class="space-y-5">
      {#if arrivedWith}
        <p
          class="text-body text-danger-text"
          role="alert"
          data-testid="signin-arrived-error"
        >
          {arrivedWith}
        </p>
      {/if}
      {#if offer('password')}
        <PasswordSignInForm offer={offer('password')!} {busy} onsubmit={withPassword} />
      {/if}
      {#if error}
        <p class="text-body text-danger-text" role="alert" data-testid="signin-error">
          {error}
        </p>
      {/if}

      {#if offer('passkey')}
        {@const o = offer('passkey')!}
        {@const can = o.offered && passkeysSupported()}
        <Button
          class="w-full justify-center touch:min-h-11"
          loading={busy}
          disabled={!can}
          disabledReason={can ? undefined : (o.reason ?? o.failure_message ?? undefined)}
          onclick={() => void withPasskey(o)}
          data-testid="signin-passkey"
        >
          {o.label}
        </Button>
        {#if !can}
          <p class="text-meta text-fg-2" data-testid="signin-passkey-reason">
            {o.reason ?? o.failure_message}
          </p>
        {/if}
      {/if}
      {#if offer('oidc')}
        {@const o = offer('oidc')!}
        {#if o.offered}
          <!-- eslint-disable svelte/no-navigation-without-resolve -- an API route that answers 303 to the provider, not a SvelteKit route -->
          <a
            class="btn w-full justify-center touch:min-h-11"
            href={oidcStartHref(returnTo === '/' ? null : returnTo)}
            data-testid="signin-oidc"
          >
            {o.label}
          </a>
          <!-- eslint-enable svelte/no-navigation-without-resolve -->
        {:else}
          <Button
            class="w-full justify-center touch:min-h-11"
            disabled
            disabledReason={o.reason ?? o.failure_message ?? undefined}
            data-testid="signin-oidc"
          >
            {o.label}
          </Button>
          <p class="text-meta text-fg-2" data-testid="signin-oidc-reason">
            {o.reason ?? o.failure_message}
          </p>
        {/if}
      {/if}
      <p class="text-meta text-fg-2" data-testid="signin-help">{status.account_help}</p>
    </div>
  {/if}
</PublicShell>
