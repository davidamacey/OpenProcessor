<script lang="ts">
  /**
   * A person of this library that may be the same as one in a library shared with the owner of
   * this one. The server proposes it from the faces; the picture is a photo the share shows, and no
   * name of the other library's person is ever served. Accepting links the two so the shared
   * library's names carry over; refusing and accepting can both be undone.
   */
  import FollowedJob from '$lib/components/library/running/FollowedJob.svelte';
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import Disclosure from '$components/ui/Disclosure.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { JobRefWire, PersonLink, PersonLinks } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { apiErrorText } from '$lib/api_errors';
  import {
    acceptPersonLink,
    findPersonLinks,
    getPersonLinks,
    refusePersonLink,
    removePersonLink,
  } from '$lib/api_sharing';
  import { ReadState } from '$lib/sharing/readState.svelte';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    personId: string;
  }
  let { personId }: Props = $props();
  const links = new ReadState<PersonLinks>((s) => getPersonLinks(personId, s));
  let busy = $state(false);
  let looking = $state(false);
  let look = $state.raw<JobRefWire | null>(null);

  onMount(() => {
    void links.load();
    return () => links.dispose();
  });

  const proposed = $derived(
    (links.data?.links ?? []).filter((l) => l.state === 'proposed').length,
  );

  async function act(
    call: () => Promise<PersonLinks>,
    done: string,
    undo?: () => Promise<PersonLinks>,
  ): Promise<void> {
    if (busy) return;
    busy = true;
    try {
      links.set(await call());
      toastStore.push({
        kind: 'success',
        text: done,
        ttl_ms: 8000,
        action: undo
          ? {
              label: 'Undo',
              run: () => {
                void undo().then(
                  (next) => links.set(next),
                  (e) => toastStore.error(apiErrorText(e)),
                );
              },
            }
          : undefined,
      });
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      busy = false;
    }
  }

  const accept = (l: PersonLink): Promise<void> =>
    act(
      () => acceptPersonLink(personId, l.link_id),
      `Linked to ${l.owner_name}'s person`,
      () => removePersonLink(personId, l.link_id),
    );
  const refuse = (l: PersonLink): Promise<void> =>
    act(
      () => refusePersonLink(personId, l.link_id),
      'Not the same person',
      () => removePersonLink(personId, l.link_id),
    );
  const unlink = (l: PersonLink): Promise<void> =>
    act(() => removePersonLink(personId, l.link_id), 'Link removed');

  /** Looks in the shared libraries; the matches are read again when the look ends. */
  async function lookAgain(): Promise<void> {
    if (looking) return;
    looking = true;
    try {
      look = await findPersonLinks(personId);
      toastStore.success('Looking in the shared libraries. New matches appear here.');
    } catch (e) {
      looking = false;
      toastStore.error(apiErrorText(e));
    }
  }
</script>

<div class="px-4 pb-3 md:px-gutter" data-testid="person-links">
  <Disclosure
    class="rounded-card border border-line bg-surface-1"
    summaryClass="items-center px-3 py-2 text-control text-fg-1 touch:min-h-11"
  >
    {#snippet summary()}
      Same person in shared libraries
      {#if proposed > 0}<Chip tone="accent">{proposed} to check</Chip>{/if}
    {/snippet}
    <div class="flex flex-col gap-3 border-t border-line p-3">
      {#if links.status === 'loading'}
        <Skeleton lines={2} />
      {:else if links.status === 'failed' || !links.data}
        <ErrorState
          title="The shared people did not load"
          error={links.error}
          onretry={() => void links.load()}
        />
      {:else}
        {#if links.data.sentence}
          <p class="text-body text-fg-2" data-testid="person-links-sentence">
            {links.data.sentence}
          </p>
        {:else if links.data.links.length === 0}
          <p class="text-body text-fg-2" data-testid="person-links-none">
            Nobody in a library shared with you has been matched to this person yet.
          </p>
        {/if}
        <ul class="flex flex-col gap-3">
          {#each links.data.links as l (l.link_id)}
            <li class="flex flex-wrap items-center gap-3" data-testid="person-link">
              <img
                class="size-14 shrink-0 rounded-card bg-surface-2 object-cover"
                src={resolveApiUrl(l.crop_url)}
                alt={`A photo of the person in ${l.owner_name}'s library`}
                loading="lazy"
                decoding="async"
              />
              <span class="min-w-0 flex-1 text-body text-fg-1">
                {#if l.state === 'proposed'}
                  A person in {l.owner_name}'s library may be {l.person_name ??
                    'this person'}. Is it the same?
                {:else if l.state === 'accepted'}
                  Linked to a person in {l.owner_name}'s library.
                  {#if l.active}<Chip tone="success">Names are shared</Chip>{/if}
                {:else}
                  You said this is not the same person as in {l.owner_name}'s library.
                {/if}
              </span>
              <span class="flex flex-wrap gap-2">
                {#if l.state === 'proposed'}
                  <Button
                    variant="primary"
                    icon="check"
                    disabled={busy}
                    class="touch:min-h-11"
                    data-testid="person-link-accept"
                    onclick={() => void accept(l)}
                  >
                    Same person
                  </Button>
                  <Button
                    icon="x"
                    disabled={busy}
                    class="touch:min-h-11"
                    data-testid="person-link-refuse"
                    onclick={() => void refuse(l)}
                  >
                    Not the same
                  </Button>
                {:else}
                  <Button
                    icon="undo-2"
                    disabled={busy}
                    class="touch:min-h-11"
                    data-testid="person-link-undo"
                    onclick={() => void unlink(l)}
                  >
                    {l.state === 'accepted' ? 'Remove the link' : 'Undo'}
                  </Button>
                {/if}
              </span>
            </li>
          {/each}
        </ul>
        <div>
          <Button
            size="sm"
            icon="search"
            disabled={busy}
            loading={looking}
            data-testid="person-links-find"
            onclick={() => void lookAgain()}
          >
            Look again
          </Button>
          {#if look}
            {#key look}
              <FollowedJob
                jobId={look.id}
                label={look.kind_label}
                bind:busy={looking}
                onended={() => links.load(true)}
              />
            {/key}
          {/if}
        </div>
      {/if}
    </div>
  </Disclosure>
</div>
