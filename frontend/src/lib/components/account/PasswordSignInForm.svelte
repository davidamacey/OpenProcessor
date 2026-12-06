<script lang="ts">
  /**
   * The email-and-password form of the sign-in page. Paste is allowed and the fields carry the
   * `autocomplete` values a password manager reads (OWASP ASVS 6.2.7; HTML autofill spec).
   */
  import Button from '$components/ui/Button.svelte';
  import PasswordInput from '$components/ui/PasswordInput.svelte';
  import type { AuthMethodOffer } from '$lib/api_account';

  interface Props {
    offer: AuthMethodOffer;
    busy: boolean;
    onsubmit: (email: string, password: string) => void;
  }
  let { offer, busy, onsubmit }: Props = $props();
  let email = $state('');
  let password = $state('');

  function submit(e: SubmitEvent): void {
    e.preventDefault();
    onsubmit(email, password);
  }
</script>

<form class="space-y-3" onsubmit={submit} data-testid="password-form">
  <div>
    <label class="mb-1 block text-control text-fg-1" for="signin-email">Email</label>
    <input
      id="signin-email"
      class="input w-full"
      type="email"
      name="email"
      autocomplete="username"
      required
      disabled={!offer.offered}
      bind:value={email}
      data-testid="signin-email"
    />
  </div>
  <div>
    <label class="mb-1 block text-control text-fg-1" for="signin-password">
      Password
    </label>
    <PasswordInput
      id="signin-password"
      name="password"
      autocomplete="current-password"
      required
      disabled={!offer.offered}
      bind:value={password}
      data-testid="signin-password"
      toggleTestid="signin-password-toggle"
    />
  </div>
  <Button
    type="submit"
    variant="primary"
    class="w-full justify-center touch:min-h-11"
    loading={busy}
    disabled={!offer.offered}
    disabledReason={offer.offered ? undefined : (offer.reason ?? undefined)}
    data-testid="signin-submit"
  >
    {offer.label}
  </Button>
  {#if !offer.offered && offer.reason}
    <p class="text-meta text-fg-2" data-testid="signin-password-reason">{offer.reason}</p>
  {/if}
</form>
