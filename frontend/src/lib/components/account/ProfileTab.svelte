<script lang="ts">
  /**
   * Profile: the name, and the email where the server says it can be edited (a provider-linked
   * account has its email from the provider). A change of email asks for a fresh proof, so it
   * goes through the step-up dialog.
   */
  import { untrack } from 'svelte';
  import UsageMeter from '$components/account/UsageMeter.svelte';
  import Button from '$components/ui/Button.svelte';
  import Section from '$components/ui/Section.svelte';
  import { patchAccount, type AccountView } from '$lib/api_account';
  import { formatInstant } from '$lib/format/date';
  import { accountAct } from './accountAct';

  interface Props {
    account: AccountView;
    onsaved: (view: AccountView) => void;
  }
  let { account, onsaved }: Props = $props();

  let name = $state(untrack(() => account.user.display_name));
  let email = $state(untrack(() => account.user.email ?? ''));
  let busy = $state(false);

  const changed = $derived(
    name.trim() !== account.user.display_name ||
      (account.email_editable && email.trim() !== (account.user.email ?? '')),
  );

  async function save(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    busy = true;
    const done = await accountAct(
      () =>
        patchAccount({
          display_name: name.trim(),
          ...(account.email_editable ? { email: email.trim() } : {}),
        }),
      'Profile saved',
    );
    busy = false;
    if (done) onsaved(done.value);
  }
</script>

<Section title="Your details">
  <form class="max-w-md space-y-3" onsubmit={save} data-testid="profile-form">
    <div>
      <label class="mb-1 block text-control text-fg-1" for="profile-name">Name</label>
      <input
        id="profile-name"
        class="input w-full"
        type="text"
        autocomplete="name"
        required
        bind:value={name}
        data-testid="profile-name"
      />
    </div>
    <div>
      <label class="mb-1 block text-control text-fg-1" for="profile-email">Email</label>
      <input
        id="profile-email"
        class="input w-full"
        type="email"
        autocomplete="email"
        readonly={!account.email_editable}
        bind:value={email}
        data-testid="profile-email"
      />
    </div>
    <dl class="grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1 text-body">
      <dt class="text-fg-2">Role</dt>
      <dd class="text-fg-1" data-testid="profile-role">{account.user.role_label}</dd>
      <dt class="text-fg-2">Last signed in</dt>
      <dd class="text-fg-1">{formatInstant(account.last_sign_in_at)}</dd>
      <dt class="text-fg-2">Account made</dt>
      <dd class="text-fg-1">{formatInstant(account.created_at)}</dd>
      <dt class="text-fg-2">Space</dt>
      <dd><UsageMeter /></dd>
    </dl>
    <Button
      type="submit"
      variant="primary"
      loading={busy}
      disabled={!changed || !name.trim()}
      disabledReason={changed ? undefined : 'Nothing has changed yet'}
      data-testid="profile-save"
    >
      Save changes
    </Button>
  </form>
</Section>
