<script lang="ts">
  /**
   * Finds who to share with: a person (the server's directory answers a name typed so far, at most
   * a few, each with a masked address to tell two of one name apart) or one of the person's own
   * groups. Picking one calls `onpick`; the role is chosen by the caller.
   */
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { UserGroup, UserPick } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { findPeople, listGroups } from '$lib/api_sharing';
  import { plural } from '$lib/format/plural';

  interface Props {
    /** A pick is being saved: the list is inert. */
    busy?: boolean;
    /** Off for a share that is only ever with one person (a partner). */
    withGroups?: boolean;
    onpickuser: (pick: UserPick) => void;
    onpickgroup?: (group: UserGroup) => void;
  }
  let { busy = false, withGroups = true, onpickuser, onpickgroup }: Props = $props();

  const SETTLE_MS = 250;

  let q = $state('');
  let people = $state.raw<UserPick[]>([]);
  let groups = $state.raw<UserGroup[]>([]);
  let searching = $state(false);
  let error = $state<string | null>(null);

  $effect(() => {
    if (!withGroups) return;
    const ctrl = new AbortController();
    listGroups(ctrl.signal).then(
      (got) => (groups = got.groups),
      () => {},
    );
    return () => ctrl.abort();
  });

  $effect(() => {
    const text = q.trim();
    if (text === '') {
      people = [];
      searching = false;
      error = null;
      return;
    }
    const ctrl = new AbortController();
    searching = true;
    const timer = setTimeout(() => {
      findPeople(text, ctrl.signal).then(
        (got) => {
          people = got.picks;
          error = null;
          searching = false;
        },
        (e) => {
          if (ctrl.signal.aborted) return;
          error = apiErrorText(e);
          searching = false;
        },
      );
    }, SETTLE_MS);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  });
</script>

<div class="flex flex-col gap-2" data-testid="grantee-picker">
  <label class="block text-body">
    <span class="mb-1 block text-meta text-fg-2">
      {withGroups ? 'Add a person or a group' : 'Find a person'}
    </span>
    <input
      class="input w-full"
      type="search"
      bind:value={q}
      autocomplete="off"
      placeholder="Start typing a name"
      data-testid="grantee-search"
    />
  </label>

  {#if error}
    <p class="text-body text-danger-text" role="alert">{error}</p>
  {/if}

  {#if q.trim() !== ''}
    {#if searching}
      <Skeleton lines={2} />
    {:else if people.length === 0 && !error}
      <p class="text-meta text-fg-2" data-testid="grantee-none">
        Nobody on this server has a name that starts with that.
      </p>
    {:else}
      <ul class="flex flex-col" aria-label="People">
        {#each people as p (p.user_id)}
          <li>
            <button
              type="button"
              class="flex w-full items-center gap-2 rounded-control px-2 py-1.5 text-left hover:bg-surface-2 touch:min-h-11"
              disabled={busy}
              data-testid="grantee-person"
              onclick={() => onpickuser(p)}
            >
              <Icon name="user-plus" size={16} class="shrink-0 text-fg-3" />
              <span class="min-w-0 flex-1 truncate text-body text-fg-1">
                {p.display_name}
              </span>
              {#if p.address_hint}
                <span class="shrink-0 text-meta text-fg-3">{p.address_hint}</span>
              {/if}
            </button>
          </li>
        {/each}
      </ul>
    {/if}
  {/if}

  {#if withGroups && groups.length > 0}
    <div>
      <p class="mb-1 text-meta font-medium text-fg-2">Your groups</p>
      <ul class="flex flex-col" aria-label="Your groups">
        {#each groups as g (g.group_id)}
          <li>
            <button
              type="button"
              class="flex w-full items-center gap-2 rounded-control px-2 py-1.5 text-left hover:bg-surface-2 touch:min-h-11"
              disabled={busy}
              data-testid="grantee-group"
              onclick={() => onpickgroup?.(g)}
            >
              <Icon name="people" size={16} class="shrink-0 text-fg-3" />
              <span class="min-w-0 flex-1 truncate text-body text-fg-1">{g.name}</span>
              <span class="shrink-0 text-meta text-fg-3">
                {plural(g.n_members, 'person', 'people')}
              </span>
            </button>
          </li>
        {/each}
      </ul>
    </div>
  {/if}
</div>
