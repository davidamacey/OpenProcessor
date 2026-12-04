<script lang="ts">
  /**
   * The gate of a share link and everything behind it: opening (a skeleton), a refusal (the
   * server's sentence), the password step, a read that failed (Retry) and, when the link is
   * open, the gallery. The page around it carries no app chrome: no sidebar, no account menu, no
   * link into the library.
   */
  import { onMount } from 'svelte';
  import PublicShell from '$components/account/PublicShell.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import LinkGallery from './LinkGallery.svelte';
  import { LinkVisit, type Entry } from './linkVisit.svelte';
  import PasswordForm from './PasswordForm.svelte';

  interface Props {
    entry: Entry;
    /** The server answered the open: the page replaces its address (the key leaves it). */
    onopened?: (linkId: string) => void;
  }
  let { entry, onopened }: Props = $props();

  const visit = new LinkVisit((id) => onopened?.(id));
  onMount(() => void visit.start(entry));
</script>

<svelte:head>
  <meta name="referrer" content="no-referrer" />
  <meta name="robots" content="noindex, nofollow" />
</svelte:head>

{#if visit.phase === 'open' && visit.view && visit.linkId}
  <LinkGallery linkId={visit.linkId} view={visit.view} />
{:else if visit.phase === 'password'}
  <PublicShell
    title="This link needs a password"
    description="Type it to see the photos."
  >
    <PasswordForm {visit} />
  </PublicShell>
{:else if visit.phase === 'refused' && visit.refusal}
  <PublicShell title={visit.refusal.title}>
    <p
      class="text-body text-fg-1"
      data-testid="link-refusal"
      data-status={visit.refusal.status}
    >
      {visit.refusal.text}
    </p>
  </PublicShell>
{:else if visit.phase === 'failed'}
  <PublicShell title="The link could not be opened">
    <ErrorState error={visit.failure} onretry={() => void visit.retry()} />
  </PublicShell>
{:else}
  <PublicShell title="Opening the link">
    <Skeleton lines={4} />
  </PublicShell>
{/if}
