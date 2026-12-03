<script lang="ts">
  /**
   * Change one person: name, role, space in GB (with what they use now), state, whether a passkey
   * is required, and the source folders they may add photos from. Roles, states and folders are
   * the served options; the install owner's row has no role or state control because the served
   * `owner_protected` says so. Save sends only what changed; each send asks for a fresh proof
   * first. The drawer also lists the person's sessions and can end them.
   */
  import { onMount, untrack } from 'svelte';
  import { accountAct } from '$components/account/accountAct';
  import Button from '$components/ui/Button.svelte';
  import Drawer from '$components/ui/Drawer.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { LabelledChoice } from '$lib/api_account';
  import {
    getSourceRoots,
    patchAdminUser,
    putSourceRoots,
    type AdminUserChange,
    type AdminUserView,
    type SourceRootOptions,
  } from '$lib/api_admin';
  import { apiErrorText } from '$lib/api_errors';
  import { BYTES_PER_GB, formatBytes } from '$lib/format/bytes';
  import { plural } from '$lib/format/plural';
  import UserSessionsPanel from './UserSessionsPanel.svelte';

  interface Props {
    user: AdminUserView;
    roles: LabelledChoice[];
    states: LabelledChoice[];
    onsaved: () => void;
    onlink: (user: AdminUserView) => void;
    onclose: () => void;
  }
  let { user, roles, states, onsaved, onlink, onclose }: Props = $props();

  let name = $state(untrack(() => user.display_name));
  let role = $state(untrack(() => user.role));
  let userState = $state(untrack(() => user.state));
  let passkey = $state(untrack(() => user.require_passkey));
  let gb = $state<number | null>(
    untrack(() => (user.quota_bytes === null ? null : user.quota_bytes / BYTES_PER_GB)),
  );
  let granted = $state<string[]>(untrack(() => [...user.source_roots]));
  let folders = $state<SourceRootOptions | null>(null);
  let foldersError = $state<string | null>(null);
  let busy = $state(false);
  const id = $props.id();

  onMount(() => {
    const controller = new AbortController();
    getSourceRoots(controller.signal).then(
      (r) => (folders = r),
      (e: unknown) => {
        if (!controller.signal.aborted) foldersError = apiErrorText(e);
      },
    );
    return () => controller.abort();
  });

  const quotaBytes = $derived(gb === null ? null : Math.round(gb * BYTES_PER_GB));
  const change = $derived.by<AdminUserChange>(() => {
    const c: AdminUserChange = {};
    if (name.trim() !== user.display_name) c.display_name = name.trim();
    if (!user.owner_protected && role !== user.role) c.role = role;
    if (quotaBytes !== user.quota_bytes) c.quota_bytes = quotaBytes;
    if (!user.owner_protected && userState !== user.state) {
      c.state = userState as 'active' | 'disabled';
    }
    if (passkey !== user.require_passkey) c.require_passkey = passkey;
    return c;
  });
  const foldersChanged = $derived(
    granted.length !== user.source_roots.length ||
      granted.some((g: string) => !user.source_roots.includes(g)),
  );
  const changed = $derived(Object.keys(change).length > 0 || foldersChanged);
  const stateEditable = $derived(
    !user.owner_protected && (user.state === 'active' || user.state === 'disabled'),
  );

  async function save(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    busy = true;
    let ok = true;
    if (Object.keys(change).length > 0) {
      ok =
        (await accountAct(() => patchAdminUser(user.user_id, change), 'User saved')) !==
        null;
    }
    if (ok && foldersChanged) {
      ok =
        (await accountAct(
          () => putSourceRoots(user.user_id, { root_names: granted }),
          'Source folders saved',
        )) !== null;
    }
    busy = false;
    if (ok) {
      onsaved();
      onclose();
    }
  }
</script>

<Drawer label="Edit {user.display_name}" side="right" widthClass="w-[28rem]" {onclose}>
  <form class="space-y-4 p-4" onsubmit={save} data-testid="user-edit-form">
    <div>
      <label class="mb-1 block text-control text-fg-1" for="ue-name-{id}">Name</label>
      <input
        id="ue-name-{id}"
        class="input w-full"
        type="text"
        maxlength="200"
        required
        bind:value={name}
        data-testid="user-name"
      />
      <p class="mt-1 text-meta text-fg-2" data-testid="user-edit-email">
        {user.email ?? '—'}
      </p>
    </div>
    {#if !user.owner_protected}
      <div>
        <label class="mb-1 block text-control text-fg-1" for="ue-role-{id}">Role</label>
        <select
          id="ue-role-{id}"
          class="select w-full"
          bind:value={role}
          data-testid="user-role"
        >
          {#each roles as r (r.value)}
            <option value={r.value}>{r.label}</option>
          {/each}
        </select>
      </div>
    {/if}
    {#if stateEditable}
      <div>
        <label class="mb-1 block text-control text-fg-1" for="ue-state-{id}">State</label>
        <select
          id="ue-state-{id}"
          class="select w-full"
          bind:value={userState}
          aria-describedby="ue-state-help-{id}"
          data-testid="user-state"
        >
          {#each states as s (s.value)}
            <option value={s.value}>{s.label}</option>
          {/each}
        </select>
        <p id="ue-state-help-{id}" class="mt-1 text-meta text-fg-2">
          A disabled user cannot sign in and is signed out now.
        </p>
      </div>
    {/if}
    <div>
      <label class="mb-1 block text-control text-fg-1" for="ue-gb-{id}">
        Space in GB
      </label>
      <input
        id="ue-gb-{id}"
        class="input w-full"
        type="number"
        min="0"
        step="any"
        inputmode="decimal"
        aria-describedby="ue-gb-help-{id}"
        bind:value={gb}
        data-testid="user-quota"
      />
      <p id="ue-gb-help-{id}" class="mt-1 text-meta text-fg-2" data-testid="user-usage">
        Uses {formatBytes(user.used_bytes)} in
        {plural(user.library_count, 'library', 'libraries')} with
        {plural(user.photo_count, 'photo')}. Empty means no limit.
      </p>
    </div>
    <label class="flex items-start gap-2 text-body text-fg-1">
      <input
        type="checkbox"
        class="mt-1"
        bind:checked={passkey}
        data-testid="user-require-passkey"
      />
      <span>
        Require a passkey
        <span class="block text-meta text-fg-2">
          They can no longer sign in with a password. They need a passkey first.
        </span>
      </span>
    </label>
    <fieldset>
      <legend class="mb-1 text-control text-fg-1">Source folders</legend>
      {#if role === 'admin'}
        <p class="text-meta text-fg-2" data-testid="user-roots-admin">
          Administrators can use every source folder.
        </p>
      {:else if foldersError}
        <p class="text-body text-danger-text" role="alert">{foldersError}</p>
      {:else if !folders}
        <Skeleton lines={2} />
      {:else if folders.roots.length === 0}
        <p class="text-meta text-fg-2">The server offers no source folders.</p>
      {:else}
        <div class="space-y-1">
          {#each folders.roots as r (r.root_name)}
            <label class="flex items-center gap-2 text-body text-fg-1">
              <input
                type="checkbox"
                value={r.root_name}
                bind:group={granted}
                data-testid="user-root-{r.root_name}"
              />
              {r.label}
            </label>
          {/each}
        </div>
        <p class="mt-1 text-meta text-fg-2">
          Folders on the server they may add photos from.
        </p>
      {/if}
    </fieldset>
    <div class="flex flex-wrap items-center justify-between gap-2">
      {#if user.setup_link_allowed}
        <Button icon="link" onclick={() => onlink(user)} data-testid="user-edit-link">
          New setup link
        </Button>
      {:else}
        <span></span>
      {/if}
      <div class="flex gap-2">
        <Button onclick={onclose}>Cancel</Button>
        <Button
          type="submit"
          variant="primary"
          loading={busy}
          disabled={!changed || !name.trim()}
          disabledReason="Nothing has changed yet"
          data-testid="user-save"
        >
          Save changes
        </Button>
      </div>
    </div>
  </form>
  <div class="border-t border-line p-4">
    <UserSessionsPanel userId={user.user_id} name={user.display_name} />
  </div>
</Drawer>
