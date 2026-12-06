<script lang="ts">
  /** Change password: the current one and a new one (the length rule is the served hint), after a fresh proof. */
  import Button from '$components/ui/Button.svelte';
  import PasswordInput from '$components/ui/PasswordInput.svelte';
  import Section from '$components/ui/Section.svelte';
  import { changePassword } from '$lib/api_account';
  import { accountAct } from './accountAct';

  interface Props {
    hint: string;
  }
  let { hint }: Props = $props();
  let current = $state('');
  let password = $state('');
  let busy = $state(false);

  async function save(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    busy = true;
    const done = await accountAct(
      () => changePassword({ current_password: current, new_password: password }),
      'Password changed',
    );
    busy = false;
    if (done) {
      current = '';
      password = '';
    }
  }
</script>

<Section title="Password">
  <form class="max-w-md space-y-3" onsubmit={save} data-testid="password-change-form">
    <div>
      <label class="mb-1 block text-control text-fg-1" for="current-password">
        Current password
      </label>
      <PasswordInput
        id="current-password"
        autocomplete="current-password"
        showLabel="Show current password"
        required
        bind:value={current}
        data-testid="current-password"
        toggleTestid="current-password-toggle"
      />
    </div>
    <div>
      <label class="mb-1 block text-control text-fg-1" for="new-password">
        New password
      </label>
      <PasswordInput
        id="new-password"
        autocomplete="new-password"
        showLabel="Show new password"
        required
        aria-describedby="new-password-hint"
        bind:value={password}
        data-testid="new-password"
        toggleTestid="new-password-toggle"
      />
      <p id="new-password-hint" class="mt-1 text-meta text-fg-2">{hint}</p>
    </div>
    <Button
      type="submit"
      loading={busy}
      disabled={!current || !password}
      disabledReason="Type your current and a new password first"
      data-testid="password-change-submit"
    >
      Change password
    </Button>
  </form>
</Section>
