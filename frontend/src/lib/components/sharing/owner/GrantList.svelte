<script lang="ts">
  import { untrack } from 'svelte';
  /**
   * The people and groups an album is shared with: each with a role (the served roles and their
   * help), removable, and a picker to add more. A change applies at once and the server's answer
   * (the whole share) replaces what is on screen; a refusal is shown as the server worded it.
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type {
    AlbumShare,
    Grant,
    RoleChoice,
    UserGroup,
    UserPick,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { addGrant, editGrant, removeGrant } from '$lib/api_sharing';
  import { plural } from '$lib/format/plural';
  import { toastStore } from '$stores/toast.svelte';
  import GranteePicker from './GranteePicker.svelte';

  type Role = RoleChoice['value'];

  interface Props {
    albumId: string;
    share: AlbumShare;
    roles: RoleChoice[];
    onchange: (share: AlbumShare) => void;
  }
  let { albumId, share, roles, onchange }: Props = $props();

  let newRole = $state<Role>(untrack(() => roles[0]?.value ?? 'viewer'));
  let busy = $state(false);
  let error = $state<string | null>(null);

  const newRoleHelp = $derived(roles.find((r) => r.value === newRole)?.help);

  async function run(act: () => Promise<AlbumShare>, done?: string): Promise<void> {
    if (busy) return;
    busy = true;
    error = null;
    try {
      onchange(await act());
      if (done) toastStore.success(done);
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }

  const pickUser = (p: UserPick): Promise<void> =>
    run(
      () => addGrant(albumId, { user_id: p.user_id, group_id: null, role: newRole }),
      `Shared with ${p.display_name}`,
    );
  const pickGroup = (g: UserGroup): Promise<void> =>
    run(
      () => addGrant(albumId, { user_id: null, group_id: g.group_id, role: newRole }),
      `Shared with ${g.name}`,
    );
  const setRole = (g: Grant, role: Role): Promise<void> =>
    run(() => editGrant(albumId, g.grant_id, { role }));
  const remove = (g: Grant): Promise<void> =>
    run(() => removeGrant(albumId, g.grant_id), `${g.name} no longer sees this album`);
</script>

<div class="flex flex-col gap-4" data-testid="grant-list">
  {#if share.grants.length === 0}
    <p class="text-body text-fg-2" data-testid="grants-empty">
      Not shared with anyone yet. Add a person or a group below.
    </p>
  {:else}
    <ul class="flex flex-col divide-y divide-line" aria-label="People with access">
      {#each share.grants as g (g.grant_id)}
        <li
          class="flex flex-wrap items-center gap-x-3 gap-y-1 py-2"
          data-testid="grant-row"
        >
          <Icon
            name={g.group_id ? 'people' : 'person'}
            size={18}
            class="shrink-0 text-fg-3"
          />
          <span class="min-w-0 flex-1">
            <span class="block truncate text-body text-fg-1" title={g.name}>
              {g.name}
            </span>
            {#if g.n_members !== null}
              <span class="block text-meta text-fg-3">
                {plural(g.n_members, 'person', 'people')}
              </span>
            {/if}
          </span>
          <select
            class="select"
            aria-label={`Role of ${g.name}`}
            value={g.role}
            disabled={busy}
            data-testid="grant-role"
            onchange={(e) => void setRole(g, e.currentTarget.value as Role)}
          >
            {#each roles as r (r.value)}
              <option value={r.value}>{r.label}</option>
            {/each}
          </select>
          <Button
            icon="x"
            variant="ghost"
            aria-label={`Stop sharing with ${g.name}`}
            disabled={busy}
            data-testid="grant-remove"
            onclick={() => void remove(g)}
          />
        </li>
      {/each}
    </ul>
  {/if}

  <div class="flex flex-col gap-3 rounded-card border border-line p-3">
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">They can</span>
      <select class="select w-full" bind:value={newRole} data-testid="new-grant-role">
        {#each roles as r (r.value)}
          <option value={r.value}>{r.label}</option>
        {/each}
      </select>
      {#if newRoleHelp}
        <span class="mt-1 block text-caption text-fg-3">{newRoleHelp}</span>
      {/if}
    </label>
    <GranteePicker
      {busy}
      onpickuser={(p) => void pickUser(p)}
      onpickgroup={(g) => void pickGroup(g)}
    />
  </div>

  {#if error}
    <p class="text-body text-danger-text" role="alert" data-testid="grant-error">
      {error}
    </p>
  {/if}
</div>
