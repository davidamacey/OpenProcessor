<script lang="ts">
  /**
   * The links of the whole library, newest first, paged by the server's keyset: what each shows,
   * its state, when it stops, when it was last opened and what guests added. A link is made from
   * an album's Share dialog; this page is where they are looked after.
   */
  import { onMount } from 'svelte';
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { ShareLink } from '$contracts/ts/libraryWire';
  import { listLinks } from '$lib/api_sharing';
  import { libraryHref } from '$lib/library/libraryUrl';
  import LinkList from './LinkList.svelte';

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let links = $state.raw<ShareLink[]>([]);
  let nextCursor = $state<string | null>(null);
  let moreBusy = $state(false);
  let moreError = $state<unknown>(null);
  let ctrl = new AbortController();

  async function load(quiet = false): Promise<void> {
    ctrl.abort();
    ctrl = new AbortController();
    const signal = ctrl.signal;
    if (!quiet) status = 'loading';
    try {
      const page = await listLinks({}, signal);
      if (signal.aborted) return;
      links = page.links;
      nextCursor = page.next_cursor;
      status = 'ready';
    } catch (e) {
      if (signal.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  async function more(): Promise<void> {
    if (moreBusy || nextCursor === null) return;
    moreBusy = true;
    moreError = null;
    try {
      const page = await listLinks({ cursor: nextCursor }, ctrl.signal);
      links = [...links, ...page.links];
      nextCursor = page.next_cursor;
    } catch (e) {
      if (!ctrl.signal.aborted) moreError = e;
    } finally {
      moreBusy = false;
    }
  }

  onMount(() => {
    void load();
    return () => ctrl.abort();
  });
</script>

<Section
  title="Links"
  description="Anyone who has a link can see what it shows, with no account."
>
  <div data-testid="links-page">
    {#if status === 'loading'}
      <div data-testid="links-loading"><Skeleton lines={4} /></div>
    {:else if status === 'failed'}
      <ErrorState title="The links did not load" {error} onretry={() => void load()} />
    {:else if links.length === 0}
      <EmptyState
        icon="link"
        title="No links yet"
        description="Open an album, choose Share, then Link, to make one."
      >
        {#snippet action()}
          <a
            class="btn btn-primary"
            href={resolve(libraryHref('/library/albums') as '/')}
            data-testid="links-to-albums"
          >
            Go to albums
          </a>
        {/snippet}
      </EmptyState>
    {:else}
      <LinkList label="Links of this library" {links} onchanged={() => void load(true)} />
      {#if moreError}
        <ErrorState
          title="More links did not load"
          error={moreError}
          onretry={() => void more()}
        />
      {/if}
      {#if nextCursor !== null}
        <div class="flex justify-center py-4">
          <Button loading={moreBusy} data-testid="links-more" onclick={() => void more()}>
            Show more links
          </Button>
        </div>
      {/if}
    {/if}
  </div>
</Section>
