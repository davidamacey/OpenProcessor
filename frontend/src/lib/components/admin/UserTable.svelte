<script lang="ts">
  /**
   * The server's people: name and email, role, state, space used against the quota, the last
   * sign-in and the acts on each. Which acts a row offers is the served row's own flags: the
   * install owner offers no role, state, deletion or setup-link change (`owner_protected`), a
   * person being deleted offers only to cancel it. Every label and state word is served.
   */
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import DataTable, { type Column } from '$components/ui/DataTable.svelte';
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
  import type { AdminUserView } from '$lib/api_admin';
  import { formatBytes } from '$lib/format/bytes';
  import { formatInstant } from '$lib/format/date';

  interface Props {
    users: AdminUserView[];
    onedit: (user: AdminUserView) => void;
    onlink: (user: AdminUserView) => void;
    onstate: (user: AdminUserView, state: 'active' | 'disabled') => void;
    ondelete: (user: AdminUserView) => void;
    onrestore: (user: AdminUserView) => void;
  }
  let { users, onedit, onlink, onstate, ondelete, onrestore }: Props = $props();

  const columns: Column<AdminUserView>[] = [
    { id: 'who', label: 'Person', value: (u) => u.display_name.toLowerCase() },
    { id: 'role', label: 'Role', value: (u) => u.role_label },
    { id: 'state', label: 'State', value: (u) => u.state_label },
    { id: 'space', label: 'Space used', value: (u) => u.used_bytes, numeric: true },
    { id: 'seen', label: 'Last signed in', value: (u) => u.last_sign_in_at ?? '' },
    { id: 'acts', label: 'Actions', acts: true },
  ];
  const TONE: Record<string, 'success' | 'info' | 'warn' | 'danger' | 'neutral'> = {
    active: 'success',
    pending: 'info',
    disabled: 'warn',
    deleting: 'danger',
    deleted: 'neutral',
  };

  function more(user: AdminUserView): MenuItem[] {
    if (user.state === 'deleting') {
      if (!user.delete_cancellable) return [];
      return [
        {
          id: 'restore',
          label: 'Cancel deletion',
          icon: 'undo-2',
          onselect: () => onrestore(user),
          testid: 'user-restore',
        },
      ];
    }
    const items: MenuItem[] = [];
    if (user.setup_link_allowed) {
      items.push({
        id: 'link',
        label: 'New setup link',
        icon: 'link',
        onselect: () => onlink(user),
        testid: 'user-link',
      });
    }
    if (!user.owner_protected) {
      items.push(
        user.state === 'disabled'
          ? {
              id: 'enable',
              label: 'Enable',
              icon: 'check',
              onselect: () => onstate(user, 'active'),
              testid: 'user-enable',
            }
          : {
              id: 'disable',
              label: 'Disable',
              icon: 'ban',
              onselect: () => onstate(user, 'disabled'),
              testid: 'user-disable',
            },
        {
          id: 'delete',
          label: 'Delete',
          icon: 'trash',
          tone: 'danger',
          onselect: () => ondelete(user),
          testid: 'user-delete',
        },
      );
    }
    return items;
  }
</script>

<DataTable
  {columns}
  rows={users}
  rowKey={(u) => u.user_id}
  rowTestId={(u) => `user-${u.user_id}`}
  label="Users"
>
  {#snippet cell(row, col)}
    {#if col.id === 'who'}
      <span class="block font-medium text-fg-1">{row.display_name}</span>
      <span class="block text-meta text-fg-2">{row.email ?? '—'}</span>
    {:else if col.id === 'role'}
      {row.role_label}
    {:else if col.id === 'state'}
      <Chip tone={TONE[row.state] ?? 'neutral'}>{row.state_label}</Chip>
      {#if row.blocked_reason}
        <span class="mt-1 block max-w-xs text-meta text-fg-2" data-testid="user-blocked">
          {row.blocked_reason}
        </span>
      {/if}
    {:else if col.id === 'space'}
      <span>
        {formatBytes(row.used_bytes)}
        <span class="text-fg-2">
          {row.quota_bytes === null
            ? 'with no limit'
            : `of ${formatBytes(row.quota_bytes)}`}
        </span>
      </span>
    {:else if col.id === 'seen'}
      {formatInstant(row.last_sign_in_at)}
    {:else}
      <div class="flex items-center gap-1">
        {#if row.state !== 'deleting'}
          <Button
            size="sm"
            aria-label="Edit {row.display_name}"
            onclick={() => onedit(row)}
            data-testid="user-edit"
          >
            Edit
          </Button>
        {/if}
        {#if more(row).length > 0}
          <Menu
            label="More acts for {row.display_name}"
            triggerIcon="ellipsis"
            items={more(row)}
            align="end"
            triggerClass="btn-sm btn-ghost"
            triggerTestid="user-more"
          />
        {/if}
      </div>
    {/if}
  {/snippet}
</DataTable>
