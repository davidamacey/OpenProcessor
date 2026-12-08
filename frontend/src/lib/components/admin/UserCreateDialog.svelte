<script lang="ts">
  /**
   * Add a user: email, name, role (the served roles), space in GB (empty is no limit) and
   * whether they must use a passkey. The person starts waiting to set up; the setup link comes
   * back once, in the dialog that follows.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { LabelledChoice } from '$lib/api_account';
  import type { AdminUserCreate } from '$lib/api_admin';
  import { BYTES_PER_GB } from '$lib/format/bytes';

  interface Props {
    roles: LabelledChoice[];
    busy: boolean;
    onsubmit: (body: AdminUserCreate) => void;
    oncancel: () => void;
  }
  let { roles, busy, onsubmit, oncancel }: Props = $props();

  let email = $state('');
  let name = $state('');
  let role = $state('');
  let gb = $state<number | null>(null);
  let passkey = $state(false);
  const id = $props.id();
  // The served list's last entry is the least privileged way in (`user`); until the person picks
  // one the select shows the first served role.
  const chosen = $derived(
    role || roles.find((r) => r.value === 'user')?.value || roles[0]?.value,
  );

  function submit(e: SubmitEvent): void {
    e.preventDefault();
    onsubmit({
      email: email.trim(),
      display_name: name.trim(),
      role: chosen ?? 'user',
      quota_bytes: gb === null ? null : Math.round(gb * BYTES_PER_GB),
      require_passkey: passkey,
    });
  }
</script>

<Modal label="Add a user" onclose={oncancel}>
  <form class="space-y-4" onsubmit={submit} data-testid="user-create-form">
    <h2 class="text-title font-semibold text-fg-1">Add a user</h2>
    <div>
      <label class="mb-1 block text-control text-fg-1" for="uc-name-{id}">Name</label>
      <input
        id="uc-name-{id}"
        class="input w-full"
        type="text"
        maxlength="200"
        required
        bind:value={name}
        data-testid="user-name"
      />
    </div>
    <div>
      <label class="mb-1 block text-control text-fg-1" for="uc-email-{id}">Email</label>
      <input
        id="uc-email-{id}"
        class="input w-full"
        type="email"
        required
        autocomplete="off"
        aria-describedby="uc-email-help-{id}"
        bind:value={email}
        data-testid="user-email"
      />
      <p id="uc-email-help-{id}" class="mt-1 text-meta text-fg-2">
        They sign in with this address. The server does not send email: you give them the
        link.
      </p>
    </div>
    <div>
      <label class="mb-1 block text-control text-fg-1" for="uc-role-{id}">Role</label>
      <select
        id="uc-role-{id}"
        class="select w-full"
        value={chosen}
        onchange={(e) => (role = e.currentTarget.value)}
        data-testid="user-role"
      >
        {#each roles as r (r.value)}
          <option value={r.value}>{r.label}</option>
        {/each}
      </select>
    </div>
    <div>
      <label class="mb-1 block text-control text-fg-1" for="uc-gb-{id}">
        Space in GB
      </label>
      <input
        id="uc-gb-{id}"
        class="input w-full"
        type="number"
        min="0"
        step="any"
        inputmode="decimal"
        aria-describedby="uc-gb-help-{id}"
        bind:value={gb}
        data-testid="user-quota"
      />
      <p id="uc-gb-help-{id}" class="mt-1 text-meta text-fg-2">
        How much they may upload. Leave empty for no limit.
      </p>
    </div>
    <label class="flex items-start gap-2 text-body text-fg-1">
      <input
        type="checkbox"
        class="mt-1"
        bind:checked={passkey}
        data-testid="user-passkey"
      />
      <span>
        Require a passkey
        <span class="block text-meta text-fg-2">
          They set up a passkey instead of a password.
        </span>
      </span>
    </label>
    <div class="flex justify-end gap-2">
      <Button onclick={oncancel}>Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        loading={busy}
        disabled={!email.trim() || !name.trim() || roles.length === 0}
        disabledReason="Give a name and an email"
        data-testid="user-create"
      >
        Add user
      </Button>
    </div>
  </form>
</Modal>
