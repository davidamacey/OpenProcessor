<script lang="ts">
  /**
   * The step-up dialog. Opens when an act answers 403 `reauth_required` (`stepUp.run`): the
   * person proves who they are again with a password or a passkey (a provider is a link, it
   * leaves the page), and the act then runs once more. The ways offered, and the words for a
   * way that is off, are served with the session.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import PasswordInput from '$components/ui/PasswordInput.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import {
    getSession,
    oidcReauthHref,
    reauthPasskeyOptions,
    reauthPasskeyVerify,
    reauthWithPassword,
    type AuthMethodOffer,
  } from '$lib/api_account';
  import { ApiError, apiErrorText } from '$lib/api_errors';
  import { authenticate, CeremonyCancelled, passkeysSupported } from './passkeyCeremony';
  import { stepUp } from './stepUp.svelte';

  let methods = $state<AuthMethodOffer[] | null>(null);
  let loadError = $state<string | null>(null);
  let password = $state('');
  let busy = $state(false);
  let error = $state<string | null>(null);

  $effect(() => {
    if (!stepUp.open) {
      methods = null;
      loadError = null;
      password = '';
      error = null;
      return;
    }
    const controller = new AbortController();
    getSession(controller.signal).then(
      (s) => (methods = s.reauth_methods),
      (e: unknown) => {
        if (!controller.signal.aborted) loadError = apiErrorText(e);
      },
    );
    return () => controller.abort();
  });

  // A way that is off is explained only when nothing else can be used: next to a working way
  // its reason is noise.
  const anyOffered = $derived(methods?.some((m) => m.offered) ?? false);
  const byMethod = (id: AuthMethodOffer['method']): AuthMethodOffer | undefined =>
    methods?.find((m) => m.method === id);

  async function withPassword(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    busy = true;
    error = null;
    try {
      await reauthWithPassword({ password });
      stepUp.done();
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }

  async function withPasskey(offer: AuthMethodOffer): Promise<void> {
    busy = true;
    error = null;
    try {
      const served = await reauthPasskeyOptions();
      const credential = await authenticate(served);
      await reauthPasskeyVerify({ flow_id: served.flow_id, credential });
      stepUp.done();
    } catch (err) {
      if (err instanceof CeremonyCancelled) return;
      error = err instanceof ApiError ? apiErrorText(err) : offer.failure_message;
    } finally {
      busy = false;
    }
  }
</script>

{#if stepUp.open}
  <Modal label="Confirm it is you" layer="top" onclose={() => stepUp.cancel()}>
    <h2 class="mb-1 text-title font-semibold text-fg-1">Confirm it is you</h2>
    <p class="mb-3 text-body text-fg-2">This needs a fresh check before it goes ahead.</p>
    {#if loadError}
      <p class="text-body text-danger-text" role="alert" data-testid="reauth-load-error">
        {loadError}
      </p>
    {:else if !methods}
      <Skeleton lines={3} />
    {:else}
      <div class="space-y-4">
        {#if byMethod('password')}
          {@const offer = byMethod('password')!}
          {#if offer.offered}
            <form class="space-y-2" onsubmit={withPassword}>
              <label class="block text-control text-fg-1" for="reauth-password">
                Password
              </label>
              <PasswordInput
                id="reauth-password"
                autocomplete="current-password"
                required
                bind:value={password}
                data-testid="reauth-password"
                toggleTestid="reauth-password-toggle"
              />
              <Button
                type="submit"
                variant="primary"
                loading={busy}
                disabled={!password}
                disabledReason="Type your password first"
                data-testid="reauth-confirm"
              >
                Confirm
              </Button>
            </form>
          {:else if offer.reason && !anyOffered}
            <p class="text-meta text-fg-2">{offer.reason}</p>
          {/if}
        {/if}
        {#if byMethod('passkey')}
          {@const offer = byMethod('passkey')!}
          {#if offer.offered && passkeysSupported()}
            <Button
              loading={busy}
              onclick={() => void withPasskey(offer)}
              data-testid="reauth-passkey"
            >
              {offer.label}
            </Button>
          {:else if offer.offered || !anyOffered}
            <p class="text-meta text-fg-2">{offer.reason ?? offer.failure_message}</p>
          {/if}
        {/if}
        {#if byMethod('oidc')}
          {@const offer = byMethod('oidc')!}
          {#if offer.offered}
            <!-- A provider round trip is a page change: the person repeats the act after it. -->
            <!-- eslint-disable svelte/no-navigation-without-resolve -- an API route that answers 303 to the provider, not a SvelteKit route -->
            <a class="btn" href={oidcReauthHref()} data-testid="reauth-oidc">
              {offer.label}
            </a>
            <!-- eslint-enable svelte/no-navigation-without-resolve -->
          {:else if offer.reason && !anyOffered}
            <p class="text-meta text-fg-2">{offer.reason}</p>
          {/if}
        {/if}
        {#if error}
          <p class="text-body text-danger-text" role="alert" data-testid="reauth-error">
            {error}
          </p>
        {/if}
      </div>
    {/if}
    <div class="mt-4 flex justify-end">
      <Button onclick={() => stepUp.cancel()} data-testid="reauth-cancel">Cancel</Button>
    </div>
  </Modal>
{/if}
