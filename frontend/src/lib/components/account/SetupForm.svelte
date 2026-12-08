<script lang="ts">
  /**
   * What the person fills in on the setup page: name and email, then a password or a passkey,
   * each as the server offers it (with its reason when it is off). Paste is allowed and the
   * password field is `new-password` so a password manager can make one.
   */
  import { untrack } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import PasswordInput from '$components/ui/PasswordInput.svelte';
  import {
    setupPasskeyOptions,
    setupPasskeyVerify,
    setupWithPassword,
    type AuthMethodOffer,
    type SetupInfo,
  } from '$lib/api_account';
  import { navigateAway } from '$lib/api';
  import { ApiError, apiErrorText } from '$lib/api_errors';
  import { CeremonyCancelled, passkeysSupported, register } from './passkeyCeremony';

  interface Props {
    token: string;
    info: SetupInfo;
  }
  let { token, info }: Props = $props();

  // The served values are the form's starting point only.
  let name = $state(untrack(() => info.display_name));
  let email = $state(untrack(() => info.email ?? ''));
  let password = $state('');
  let busy = $state(false);
  let emailInput = $state<HTMLInputElement | null>(null);
  const FORM_ID = 'setup-password-form';
  let error = $state<string | null>(null);

  const offer = (id: AuthMethodOffer['method']): AuthMethodOffer | undefined =>
    info.methods.find((m) => m.method === id);

  async function withPassword(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    busy = true;
    error = null;
    try {
      await setupWithPassword(token, {
        display_name: name,
        email: info.email_editable ? email : null,
        password,
      });
      navigateAway('/');
    } catch (err) {
      error = apiErrorText(err);
      busy = false;
    }
  }

  async function withPasskey(o: AuthMethodOffer): Promise<void> {
    // The browser asks for the passkey before the server sees the email, so a missing one is
    // pointed out first rather than after the authenticator has made a credential.
    if (emailInput && !emailInput.reportValidity()) return;
    busy = true;
    error = null;
    try {
      const served = await setupPasskeyOptions(token);
      const credential = await register(served);
      await setupPasskeyVerify(token, {
        flow_id: served.flow_id,
        credential,
        display_name: name,
        email: info.email_editable ? email : null,
      });
      navigateAway('/');
    } catch (err) {
      if (!(err instanceof CeremonyCancelled)) {
        error = err instanceof ApiError ? apiErrorText(err) : o.failure_message;
      }
      busy = false;
    }
  }
</script>

<div class="space-y-5" data-testid="setup-form">
  <div class="space-y-3">
    <div>
      <label class="mb-1 block text-control text-fg-1" for="setup-name">Name</label>
      <input
        id="setup-name"
        class="input w-full"
        type="text"
        name="name"
        autocomplete="name"
        required
        form={FORM_ID}
        bind:value={name}
        data-testid="setup-name"
      />
    </div>
    <div>
      <label class="mb-1 block text-control text-fg-1" for="setup-email">Email</label>
      {#if info.email_editable}
        <input
          id="setup-email"
          class="input w-full"
          type="email"
          name="email"
          autocomplete="username"
          required
          form={FORM_ID}
          bind:this={emailInput}
          bind:value={email}
          data-testid="setup-email"
        />
      {:else}
        <input
          id="setup-email"
          class="input w-full"
          type="email"
          name="email"
          autocomplete="username"
          readonly
          value={info.email ?? ''}
          data-testid="setup-email"
        />
      {/if}
    </div>
  </div>
  {#if offer('password')}
    {@const o = offer('password')!}
    <form id={FORM_ID} class="space-y-3" onsubmit={withPassword}>
      <div>
        <label class="mb-1 block text-control text-fg-1" for="setup-password">
          Password
        </label>
        <PasswordInput
          id="setup-password"
          name="new-password"
          autocomplete="new-password"
          required
          disabled={!o.offered}
          aria-describedby="setup-password-hint"
          bind:value={password}
          data-testid="setup-password"
          toggleTestid="setup-password-toggle"
        />
        <p id="setup-password-hint" class="mt-1 text-meta text-fg-2">
          {info.password_hint}
        </p>
      </div>
      <Button
        type="submit"
        variant="primary"
        class="w-full justify-center touch:min-h-11"
        loading={busy}
        disabled={!o.offered}
        disabledReason={o.offered ? undefined : (o.reason ?? undefined)}
        data-testid="setup-submit"
      >
        {o.label}
      </Button>
      {#if !o.offered && o.reason}
        <p class="text-meta text-fg-2" data-testid="setup-password-reason">{o.reason}</p>
      {/if}
    </form>
  {/if}
  {#if error}
    <p class="text-body text-danger-text" role="alert" data-testid="setup-error">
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
      data-testid="setup-passkey"
    >
      {o.label}
    </Button>
    {#if !can}
      <p class="text-meta text-fg-2" data-testid="setup-passkey-reason">
        {o.reason ?? o.failure_message}
      </p>
    {/if}
  {/if}
</div>
