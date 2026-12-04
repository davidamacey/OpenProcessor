<script lang="ts">
  /**
   * Review of the photos a rule might cover, best match first, one at a time: the picture, why
   * the server thinks it matches (each piece of evidence with its strength), and two decisions
   * (keep it under the rule, or let it go) with the review keys (Enter yes, D no, N skip, the
   * arrows to move). A decision applies at once with an Undo. The order and counts are served.
   */
  import { onMount } from 'svelte';
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Kbd from '$components/ui/Kbd.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { ExclusionCandidatePhoto, ExclusionRule } from '$contracts/ts/libraryWire';
  import FaceImage from '$lib/components/library/people/FaceImage.svelte';
  import { resolveApiUrl } from '$lib/api';
  import { getExclusion, getExclusionCandidates } from '$lib/api_libraryExclusions';
  import { CandidateQueue } from '$lib/components/library/exclusions/candidateQueue.svelte';
  import { exclusionWords } from '$lib/components/library/exclusions/exclusionWords.svelte';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import { formatTotal } from '$lib/format/count';
  import { libraryHref } from '$lib/library/libraryUrl';
  import { backClick } from '$lib/navigation/historyBack';
  import { keyboardStore } from '$stores/keyboard.svelte';
  import { keymapStore } from '$stores/keymap.svelte';

  interface Props {
    ruleId: string;
  }
  let { ruleId }: Props = $props();

  // the route keys this screen by the rule

  const list = new CursorList<ExclusionCandidatePhoto>((cursor, signal) =>
    getExclusionCandidates(ruleId, { cursor }, signal).then((res) => ({
      ...res,
      items: res.photos,
    })),
  );
  // svelte-ignore state_referenced_locally
  const queue = new CandidateQueue(list, ruleId);
  let rule = $state<ExclusionRule | null>(null);

  onMount(() => {
    void list.load();
    void getExclusion(ruleId)
      .then((r) => (rule = r))
      .catch(() => (rule = null));
    return () => list.dispose();
  });

  const current = $derived(queue.current);
  const backPath = $derived(
    `/library/exclusions/${encodeURIComponent(ruleId)}` as `/library/${string}`,
  );
  const percent = new Intl.NumberFormat(undefined, { style: 'percent' });

  $effect(() => {
    keyboardStore.setScope('review');
    // Enter on the focused "Open the photo" link follows the link; it is not the confirm key.
    const reg = (id: string, run: () => void) =>
      keyboardStore.registerAction(
        id,
        (e) => (e.target instanceof HTMLAnchorElement ? false : run()),
        'review',
      );
    const offs = [
      reg('review.queue.confirm', () => void queue.decide('forced')),
      reg('review.queue.discard', () => void queue.decide('released')),
      reg('review.skip', () => queue.next()),
      reg('review.queue.next', () => queue.next()),
      reg('review.queue.prev', () => queue.prev()),
    ];
    return () => offs.forEach((off) => off());
  });
  $effect(() => {
    void exclusionWords.ensure();
  });
</script>

<PageShell data-testid="exclusion-review">
  <PageHeader
    title="Review photos"
    description={rule
      ? `Photos that might be covered by the rule for ${rule.subject_label}.`
      : undefined}
  >
    {#snippet actions()}
      <a
        class="btn btn-ghost touch:min-h-11"
        href={resolve(libraryHref(backPath) as '/')}
        onclick={backClick}
        data-testid="review-back"
      >
        Back to the rule
      </a>
    {/snippet}
  </PageHeader>

  {#if list.status === 'loading'}
    <div class="grid gap-6 md:grid-cols-2" data-testid="review-loading">
      <Skeleton block class="aspect-[4/3] w-full max-w-md" />
      <Skeleton lines={4} />
    </div>
  {:else if list.status === 'failed'}
    <ErrorState
      title="The photos to review did not load"
      error={list.error}
      onretry={() => void list.load()}
    />
  {:else if !current}
    <EmptyState
      icon="circle-check"
      title="Nothing to review"
      description="Every photo this rule might cover has been decided. New ones appear when new photos are processed."
    >
      {#snippet action()}
        <a class="btn btn-primary" href={resolve(libraryHref(backPath) as '/')}>
          Back to the rule
        </a>
      {/snippet}
    </EmptyState>
  {:else}
    <p
      class="mb-3 text-body text-fg-2 tabular-nums"
      aria-live="polite"
      data-testid="review-position"
    >
      Photo {queue.position.toLocaleString()} of {formatTotal(
        list.total,
        list.totalCapped,
        list.totalUnknown,
      )}
    </p>
    <div class="grid gap-6 md:grid-cols-2">
      <section aria-labelledby="review-this-photo">
        <h2 id="review-this-photo" class="mb-2 text-title font-semibold text-fg-1">
          This photo
        </h2>
        <img
          src={resolveApiUrl(current.thumbnail_url)}
          alt={current.alt}
          class="max-h-96 w-full max-w-md rounded-card bg-surface-2 object-contain"
          data-testid="review-photo"
        />
        <a
          class="mt-2 inline-flex min-h-6 items-center gap-1 text-body text-accent-text hover:underline touch:min-h-11"
          href={resolve(
            libraryHref(`/library/photo/${encodeURIComponent(current.image_id)}`) as '/',
          )}
          data-image-id={current.image_id}
          data-testid="review-open-photo"
        >
          Open the photo
        </a>
      </section>
      <section aria-labelledby="review-why">
        <h2 id="review-why" class="mb-2 text-title font-semibold text-fg-1">
          Why it might match
        </h2>
        <ul class="mb-4 flex flex-col gap-1" data-testid="review-evidence">
          {#each current.evidence as ev, i (i)}
            <li class="flex items-start gap-3 text-body">
              {#if ev.face_url}
                <FaceImage
                  url={ev.face_url}
                  size={160}
                  class="size-16 shrink-0 rounded-control"
                />
              {/if}
              <div class="min-w-0 grow">
                <p class="flex items-baseline justify-between gap-4">
                  <span class="text-fg-1">{exclusionWords.evidence(ev.kind)}</span>
                  <span class="text-fg-2 tabular-nums">{percent.format(ev.score)}</span>
                </p>
                <p class="text-meta text-fg-2">{exclusionWords.evidenceHelp(ev.kind)}</p>
              </div>
            </li>
          {/each}
        </ul>
        <div class="flex flex-wrap items-center gap-2" data-testid="review-acts">
          <Button
            variant="primary"
            icon="circle-check"
            loading={queue.busy}
            class="touch:min-h-11"
            data-testid="review-yes"
            onclick={() => void queue.decide('forced')}
          >
            Yes, exclude it
            <Kbd
              class="max-md:hidden"
              combo={keymapStore.combo('review.queue.confirm')}
            />
          </Button>
          <Button
            icon="circle-x"
            disabled={queue.busy}
            class="touch:min-h-11"
            data-testid="review-no"
            onclick={() => void queue.decide('released')}
          >
            No, keep it in view
            <Kbd
              class="max-md:hidden"
              combo={keymapStore.combo('review.queue.discard')}
            />
          </Button>
          <Button
            variant="ghost"
            icon="arrow-right"
            disabled={!queue.canNext}
            title={queue.canNext ? undefined : 'This is the last photo'}
            class="touch:min-h-11"
            data-testid="review-skip"
            onclick={() => queue.next()}
          >
            Skip
            <Kbd class="max-md:hidden" combo={keymapStore.combo('review.skip')} />
          </Button>
          <Button
            variant="ghost"
            icon="arrow-left"
            disabled={!queue.canPrev}
            title={queue.canPrev ? undefined : 'This is the first photo'}
            class="touch:min-h-11"
            data-testid="review-prev"
            onclick={() => queue.prev()}
          >
            Previous photo
          </Button>
        </div>
      </section>
    </div>
  {/if}
</PageShell>
