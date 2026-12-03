<script lang="ts">
  /**
   * The password step of a link. A wrong password and a lock are the server's own sentences; a
   * lock also says how long it lasts (the served `Retry-After`), counted down here, and the form
   * stays off until it is over. Paste is allowed and the field carries the autofill values a
   * password manager reads (OWASP ASVS 6.2.7).
   */
  import Button from '$components/ui/Button.svelte';
  import { formatDuration } from '$lib/format/duration';
  import type { LinkVisit } from './linkVisit.svelte';

  interface Props {
    visit: LinkVisit;
  }
  let { visit }: Props = $props();

  let password = $state('');
  let shown = $state(false);

  // One tick a second while a lock runs; the count itself lives on the browser's monotonic
  // clock (`LockedCountdown`), so the timer only asks it to look again.
  $effect(() => {
    if (!visit.lock.open) return;
    const timer = setInterval(() => visit.lock.tick(), 1000);
    return () => clearInterval(timer);
  });

  function submit(e: SubmitEvent): void {
    e.preventDefault();
    void visit.submitPassword(password);
  }
</script>

<form class="space-y-3" onsubmit={submit} data-testid="link-password-form">
  <div>
    <label class="mb-1 block text-control text-fg-1" for="link-password">Password</label>
    <div class="flex gap-2">
      <input
        id="link-password"
        class="input min-w-0 flex-1"
        type={shown ? 'text' : 'password'}
        name="password"
        autocomplete="current-password"
        required
        disabled={visit.lock.open}
        bind:value={password}
        aria-describedby="link-password-help"
        data-testid="link-password"
      />
      <Button
        variant="ghost"
        icon={shown ? 'eye-off' : 'eye'}
        aria-label={shown ? 'Hide password' : 'Show password'}
        aria-pressed={shown}
        onclick={() => (shown = !shown)}
        data-testid="link-password-toggle"
      />
    </div>
    <p id="link-password-help" class="mt-1 text-meta text-fg-2">
      The person who shared this with you set it.
    </p>
  </div>

  {#if visit.passwordError}
    <p class="text-body text-danger-text" role="alert" data-testid="link-password-error">
      {visit.passwordError}
    </p>
  {/if}
  {#if visit.lock.open}
    <p class="text-body text-fg-2" aria-live="off" data-testid="link-password-lock">
      You can try again in {formatDuration(visit.lock.secondsLeft)}.
    </p>
  {/if}

  <Button
    type="submit"
    variant="primary"
    icon="unlock"
    loading={visit.busy}
    disabled={visit.lock.open || password === ''}
    disabledReason={visit.lock.open
      ? 'The password is locked for now.'
      : 'Type the password first.'}
  >
    Open the link
  </Button>
</form>
