<script lang="ts">
  /**
   * The locked folder's door. It reads the session once and shows one of three states: no PIN yet
   * (a link to the account's PIN tab), shut (the PIN field) or open (the time left and Lock, with
   * the folder's own screen inside). The seconds left are the server's: an unlock answers them,
   * each read of the folder answers the instant it is open until, and this component only counts
   * them down. When they run out, or a read is refused as shut, the folder screen is removed and
   * with it every picture it showed.
   */
  import { onMount, type Snippet } from 'svelte';
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import PasswordInput from '$components/ui/PasswordInput.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { getSession } from '$lib/api_account';
  import { apiErrorText } from '$lib/api_errors';
  import { lockFolder, unlockFolder } from '$lib/api_libraryLocked';
  import { formatDuration } from '$lib/format/duration';
  import { LockedCountdown, secondsUntil } from '$lib/library/lockedCountdown.svelte';

  interface Handle {
    /** A read of the folder answered the instant it is open until. */
    extend: (until: string | null) => void;
    /** A read of the folder was refused because it is shut. */
    shut: () => void;
  }
  interface Props {
    children: Snippet<[Handle]>;
  }
  let { children }: Props = $props();

  type Door = 'loading' | 'failed' | 'no-pin' | 'shut' | 'open';
  let door = $state<Door>('loading');
  let failure = $state<unknown>(null);
  let attempt = $state(0);
  let pin = $state('');
  let busy = $state(false);
  let error = $state<string | null>(null);
  /** The server's words for why the folder is shut, when it gave some. */
  let said = $state<string | null>(null);
  const countdown = new LockedCountdown();
  const id = $props.id();

  $effect(() => {
    void attempt;
    const controller = new AbortController();
    door = 'loading';
    failure = null;
    getSession(controller.signal).then(
      (s) => {
        if (!s.user.has_pin) door = 'no-pin';
        else if (s.elevated_until && secondsUntil(s.elevated_until) > 0) {
          countdown.set(secondsUntil(s.elevated_until));
          door = 'open';
        } else door = 'shut';
      },
      (e: unknown) => {
        if (controller.signal.aborted) return;
        failure = e;
        door = 'failed';
      },
    );
    return () => controller.abort();
  });

  onMount(() => {
    const timer = setInterval(() => {
      countdown.tick();
      if (door === 'open' && !countdown.open) door = 'shut';
    }, 1000);
    return () => clearInterval(timer);
  });

  async function unlock(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    busy = true;
    error = null;
    try {
      const answer = await unlockFolder({ pin });
      pin = '';
      said = null;
      countdown.set(answer.seconds_left);
      door = answer.elevated ? 'open' : 'shut';
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }

  async function lock(): Promise<void> {
    busy = true;
    try {
      const answer = await lockFolder();
      said = answer.sentence;
      countdown.clear();
      door = 'shut';
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }

  const handle: Handle = {
    extend: (until) => countdown.set(secondsUntil(until)),
    shut: () => {
      countdown.clear();
      door = 'shut';
    },
  };
</script>

<PageShell width="full">
  <PageHeader
    title="Locked folder"
    description={door === 'open'
      ? undefined
      : 'Photos you moved here are kept out of every other screen until you open the folder with your PIN.'}
  >
    {#snippet actions()}
      {#if door === 'open'}
        <span class="text-body text-fg-2 tabular-nums" data-testid="locked-time-left">
          Open for {formatDuration(countdown.secondsLeft)}
        </span>
        <Button
          icon="lock"
          loading={busy}
          onclick={() => void lock()}
          data-testid="locked-lock"
        >
          Lock
        </Button>
      {/if}
    {/snippet}
  </PageHeader>

  {#if door === 'loading'}
    <Skeleton lines={4} />
  {:else if door === 'failed'}
    <ErrorState error={failure} onretry={() => attempt++} />
  {:else if door === 'no-pin'}
    <div data-testid="locked-no-pin">
      <EmptyState
        icon="lock"
        title="Set a PIN first"
        description="Set it in your account settings, then come back here."
      >
        {#snippet action()}
          <a class="btn btn-primary" href="{resolve('/account')}?tab=locked-folder">
            Open account settings
          </a>
        {/snippet}
      </EmptyState>
    </div>
  {:else if door === 'shut'}
    <form class="max-w-sm space-y-3" onsubmit={unlock} data-testid="locked-shut">
      {#if said}
        <p class="text-body text-fg-2" data-testid="locked-said">{said}</p>
      {/if}
      <div>
        <label class="mb-1 block text-control text-fg-1" for="locked-pin-{id}">PIN</label>
        <PasswordInput
          id="locked-pin-{id}"
          class="tracking-widest"
          inputmode="numeric"
          pattern="[0-9]*"
          maxlength={6}
          autocomplete="off"
          showLabel="Show PIN"
          required
          aria-describedby="locked-pin-help-{id}"
          bind:value={pin}
          data-testid="locked-pin"
          toggleTestid="locked-pin-toggle"
        />
        <p id="locked-pin-help-{id}" class="mt-1 text-meta text-fg-2">
          The PIN you set in your account.
        </p>
      </div>
      {#if error}
        <p class="text-body text-danger-text" role="alert" data-testid="locked-error">
          {error}
        </p>
      {/if}
      <Button
        type="submit"
        variant="primary"
        icon="lock"
        loading={busy}
        disabled={!/^\d{6}$/.test(pin)}
        disabledReason="Type your six-digit PIN"
        data-testid="locked-unlock"
      >
        Unlock
      </Button>
    </form>
  {:else}
    {@render children(handle)}
  {/if}
</PageShell>
