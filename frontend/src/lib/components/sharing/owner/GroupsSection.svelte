<script lang="ts">
  /**
   * The groups of accounts a person made ("Family") so an album can be shared with all of them at
   * once. A person added to a group later sees every album shared with it at their next visit.
   * The whole member list is sent on each change; the server's answer replaces what is shown.
   */
  import { onMount } from 'svelte';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import Card from '$components/ui/Card.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import Disclosure from '$components/ui/Disclosure.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { UserGroup, UserGroups, UserPick } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    createGroup,
    deleteGroup,
    listGroups,
    putGroupMembers,
    renameGroup,
  } from '$lib/api_sharing';
  import { plural } from '$lib/format/plural';
  import { ReadState } from '$lib/sharing/readState.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import GranteePicker from './GranteePicker.svelte';

  const groups = new ReadState<UserGroups>((s) => listGroups(s));

  let creating = $state(false);
  let newName = $state('');
  let renaming = $state<{ id: string; name: string } | null>(null);
  let deleting = $state<UserGroup | null>(null);
  let busy = $state(false);
  let error = $state<string | null>(null);

  onMount(() => {
    void groups.load();
    return () => groups.dispose();
  });

  async function run(act: () => Promise<unknown>, done?: string): Promise<boolean> {
    if (busy) return false;
    busy = true;
    error = null;
    try {
      await act();
      await groups.load(true);
      if (done) toastStore.success(done);
      return true;
    } catch (e) {
      error = apiErrorText(e);
      return false;
    } finally {
      busy = false;
    }
  }

  async function create(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    const name = newName.trim();
    if (name === '') return;
    if (await run(() => createGroup({ name, user_ids: [] }), `Group "${name}" made`)) {
      creating = false;
      newName = '';
    }
  }

  async function rename(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (!renaming || renaming.name.trim() === '') return;
    const name = renaming.name.trim();
    const id = renaming.id;
    if (await run(() => renameGroup(id, { name }), `Renamed to "${name}"`))
      renaming = null;
  }

  const idsOf = (g: UserGroup): string[] => g.members.map((m) => m.user_id);
  const addMember = (g: UserGroup, p: UserPick): Promise<boolean> =>
    run(
      () => putGroupMembers(g.group_id, { user_ids: [...idsOf(g), p.user_id] }),
      `${p.display_name} added to "${g.name}"`,
    );
  const removeMember = (g: UserGroup, p: UserPick): Promise<boolean> =>
    run(
      () =>
        putGroupMembers(g.group_id, {
          user_ids: idsOf(g).filter((id) => id !== p.user_id),
        }),
      `${p.display_name} removed from "${g.name}"`,
    );

  async function remove(): Promise<void> {
    if (!deleting) return;
    const gone = deleting;
    await run(() => deleteGroup(gone.group_id), `Group "${gone.name}" deleted`);
    deleting = null;
  }
</script>

<Section
  title="Groups"
  description="Share an album with a whole group at once, such as your family."
>
  {#snippet actions()}
    {#if !creating && groups.status === 'ready'}
      <Button icon="plus" data-testid="group-new" onclick={() => (creating = true)}>
        New group
      </Button>
    {/if}
  {/snippet}

  <div class="flex flex-col gap-3" data-testid="groups-section">
    {#if creating}
      <form
        class="flex flex-wrap items-end gap-2 rounded-card border border-line p-3"
        onsubmit={create}
        data-testid="group-create-form"
      >
        <label class="block min-w-0 flex-1 text-body">
          <span class="mb-1 block text-meta text-fg-2">Group name</span>
          <input
            class="input w-full"
            type="text"
            maxlength="80"
            required
            bind:value={newName}
            data-testid="group-name"
          />
        </label>
        <Button class="touch:min-h-11" disabled={busy} onclick={() => (creating = false)}>
          Cancel
        </Button>
        <Button
          type="submit"
          variant="primary"
          class="touch:min-h-11"
          loading={busy}
          disabled={newName.trim() === ''}
          data-testid="group-create"
        >
          Make the group
        </Button>
      </form>
    {/if}

    {#if error}
      <p class="text-body text-danger-text" role="alert" data-testid="groups-error">
        {error}
      </p>
    {/if}

    {#if groups.status === 'loading'}
      <div data-testid="groups-loading"><Skeleton lines={3} /></div>
    {:else if groups.status === 'failed' || !groups.data}
      <ErrorState
        title="Your groups did not load"
        error={groups.error}
        onretry={() => void groups.load()}
      />
    {:else if groups.data.groups.length === 0}
      {#if !creating}
        <EmptyState
          icon="people"
          title="No groups yet"
          description="Make a group of the people you often share with, then pick it in an album's Share dialog."
        />
      {/if}
    {:else}
      {#each groups.data.groups as g (g.group_id)}
        <Card data-testid="group-card">
          <div class="flex flex-wrap items-center justify-between gap-2">
            {#if renaming?.id === g.group_id}
              <form class="flex min-w-0 flex-1 items-center gap-2" onsubmit={rename}>
                <input
                  class="input min-w-0 flex-1"
                  type="text"
                  maxlength="80"
                  aria-label="Group name"
                  bind:value={renaming.name}
                  data-testid="group-rename-input"
                />
                <Button
                  type="submit"
                  variant="primary"
                  loading={busy}
                  data-testid="group-rename-save"
                >
                  Save
                </Button>
                <Button disabled={busy} onclick={() => (renaming = null)}>Cancel</Button>
              </form>
            {:else}
              <div class="min-w-0">
                <h3 class="truncate text-title font-semibold text-fg-1" title={g.name}>
                  {g.name}
                </h3>
                <p class="text-meta text-fg-3">
                  {plural(g.n_members, 'person', 'people')}
                </p>
              </div>
              <div class="flex gap-2">
                <Button
                  icon="pencil"
                  data-testid="group-rename"
                  onclick={() => (renaming = { id: g.group_id, name: g.name })}
                >
                  Rename
                </Button>
                <Button
                  icon="trash"
                  variant="danger"
                  data-testid="group-delete"
                  onclick={() => (deleting = g)}
                >
                  Delete
                </Button>
              </div>
            {/if}
          </div>
          {#if g.members.length > 0}
            <ul class="mt-3 flex flex-wrap gap-2" aria-label={`Members of ${g.name}`}>
              {#each g.members as m (m.user_id)}
                <li>
                  <Chip
                    icon="person"
                    removeLabel={`Remove ${m.display_name} from ${g.name}`}
                    onremove={() => void removeMember(g, m)}
                  >
                    {m.display_name}
                  </Chip>
                </li>
              {/each}
            </ul>
          {/if}
          <Disclosure
            class="mt-3"
            summaryClass="items-center py-1 text-control text-fg-1 touch:min-h-11"
          >
            {#snippet summary()}Add people{/snippet}
            <div class="pt-2">
              <GranteePicker
                withGroups={false}
                {busy}
                onpickuser={(p) => void addMember(g, p)}
              />
            </div>
          </Disclosure>
        </Card>
      {/each}
    {/if}
  </div>
</Section>

{#if deleting}
  <ConfirmDialog
    title="Delete this group?"
    confirmLabel="Delete group"
    danger
    {busy}
    onconfirm={() => void remove()}
    oncancel={() => (deleting = null)}
  >
    <p class="text-body text-fg-1">
      "{deleting.name}" is deleted. Albums shared with it stop being shared with its
      {plural(deleting.n_members, 'member')}, unless they were also added one by one.
    </p>
  </ConfirmDialog>
{/if}
