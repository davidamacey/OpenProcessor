<script lang="ts">
  /**
   * What waits for the person on the People screen: the faces in the review band and the people
   * without a name, each count as the server counted it (a capped count carries a plus, an
   * unfinished one says "many"). Nothing is shown when nothing waits. The unnamed people are one
   * press away (the screen's own filter); the faces to review link to the review of the person
   * the server names (`review_person_id`), which is that person's page.
   */
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { ReviewCounts } from '$contracts/ts/libraryWire';
  import { getReviewCounts } from '$lib/api_libraryPeople';
  import { pluralTotal } from '$lib/format/count';
  import { libraryHref } from '$lib/library/libraryUrl';

  interface Props {
    /** Changes when the people changed under the banner; the counts are read again. */
    version: number;
    /** Shows the people who have no name. */
    onshowunnamed: () => void;
  }
  let { version, onshowunnamed }: Props = $props();

  let counts = $state<ReviewCounts | null>(null);
  let phase = $state<'loading' | 'ready' | 'failed'>('loading');
  let attempt = $state(0);

  $effect(() => {
    void version;
    void attempt;
    const ctrl = new AbortController();
    phase = 'loading';
    getReviewCounts(ctrl.signal).then(
      (res) => {
        counts = res;
        phase = 'ready';
      },
      () => {
        if (!ctrl.signal.aborted) phase = 'failed';
      },
    );
    return () => ctrl.abort();
  });

  const faces = $derived(
    counts?.review_faces_unknown
      ? 'Many faces may be waiting for review'
      : counts && counts.review_faces > 0
        ? `${pluralTotal(counts.review_faces, counts.review_faces_capped, 'face')} to review`
        : null,
  );
  const people = $derived(
    counts?.unnamed_people_unknown
      ? 'Many people may need a name'
      : counts && counts.unnamed_people > 0
        ? `${pluralTotal(counts.unnamed_people, counts.unnamed_people_capped, 'person', 'people')} to name`
        : null,
  );
</script>

{#if phase === 'loading'}
  <div class="mb-4" data-testid="review-loading"><Skeleton lines={1} class="w-72" /></div>
{:else if phase === 'failed'}
  <p
    class="mb-4 flex flex-wrap items-center gap-3 text-body text-fg-2"
    data-testid="review-failed"
  >
    <span>What waits for review could not be read.</span>
    <Button
      size="sm"
      icon="refresh-cw"
      data-testid="review-retry"
      onclick={() => attempt++}
    >
      Try again
    </Button>
  </p>
{:else if faces || people}
  <div
    class="mb-4 flex flex-wrap items-center gap-x-4 gap-y-2 rounded-card border border-info-line bg-info-soft px-3 py-2 text-body text-info-text"
    role="status"
    data-testid="review-banner"
  >
    <Icon name="faces" size={16} />
    {#if faces}<span data-testid="review-faces">{faces}</span>{/if}
    {#if faces && counts?.review_person_id}
      <a
        class="btn btn-primary btn-sm touch:min-h-11"
        href={resolve(
          libraryHref(
            `/library/people/${encodeURIComponent(counts.review_person_id)}/review`,
          ) as '/',
        )}
        data-testid="review-open"
      >
        Review these faces
      </a>
    {/if}
    {#if people}
      <span data-testid="review-people">{people}</span>
      <Button
        size="sm"
        icon="people"
        class="touch:min-h-11"
        data-testid="review-show-unnamed"
        onclick={onshowunnamed}
      >
        Show unnamed people
      </Button>
    {/if}
  </div>
{/if}
