<script lang="ts">
  /**
   * "Who is this?": the face just drawn is given to a person already named in the library (the
   * served list, in the served order) or to a new person typed by name. The answer says whether
   * the face has match data; when it has not, the served sentence is shown. Saving applies at
   * once and offers Undo; a refusal is shown as served and nothing is kept.
   */
  import { onMount } from 'svelte';
  import Modal from '$components/Modal.svelte';
  import InfiniteFooter from '$components/ui/InfiniteFooter.svelte';
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { undoLibraryOperation } from '$lib/api_library';
  import { PEOPLE_PAGE_LIMIT, getPeople } from '$lib/api_libraryPeople';
  import { drawFace } from '$lib/api_libraryViewer';
  import { CursorList } from '$lib/components/library/people/cursorList.svelte';
  import FaceImage from '$lib/components/library/people/FaceImage.svelte';
  import type { Box } from '$lib/components/library/viewer/drawBox';
  import type { PersonCard } from '$contracts/ts/libraryWire';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    imageId: string;
    box: Box;
    onclose: () => void;
    /** The face was saved (or undone): the viewer reads the photo again. */
    onsaved: () => void;
  }
  let { imageId, box, onclose, onsaved }: Props = $props();

  const UNDO_TTL_MS = 8000;

  const people = new CursorList<PersonCard>((cursor, signal) =>
    getPeople(
      {
        include_hidden: false,
        named: true,
        sort: 'name',
        cursor,
        limit: PEOPLE_PAGE_LIMIT,
      },
      signal,
    ).then((res) => ({ ...res, items: res.people })),
  );
  onMount(() => {
    void people.load();
    return () => people.dispose();
  });

  let chosen = $state<string | null>(null);
  let name = $state('');
  let busy = $state(false);
  let error = $state<string | null>(null);
  const typed = $derived(name.trim());
  const ready = $derived(chosen !== null || typed !== '');

  async function undo(opId: string): Promise<void> {
    try {
      const undone = await undoLibraryOperation(opId);
      if (undone.sentence !== null) toastStore.success(undone.sentence);
    } catch (e) {
      toastStore.error(apiErrorText(e));
    }
    onsaved();
  }

  async function save(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (!ready || busy) return;
    busy = true;
    error = null;
    try {
      const res = await drawFace(imageId, {
        box,
        person_id: chosen,
        name: chosen === null ? typed : null,
      });
      toastStore.push({
        kind: res.has_vector ? 'success' : 'warn',
        text: res.sentence,
        ttl_ms: UNDO_TTL_MS,
        action: { label: 'Undo', run: () => void undo(res.op_id) },
      });
      onsaved();
      onclose();
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<Modal label="Who is this?" onclose={busy ? undefined : onclose}>
  <h3 class="mb-3 text-title font-semibold text-fg-1">Who is this?</h3>
  <form onsubmit={save}>
    <label class="mb-4 block text-body">
      <span class="mb-1 block text-meta text-fg-2">A new person</span>
      <input
        type="text"
        class="input w-full"
        maxlength="200"
        autocomplete="off"
        bind:value={name}
        oninput={() => (chosen = null)}
        data-testid="draw-name"
      />
      <span class="mt-1 block text-caption text-fg-3">
        Type a name, or choose someone already named below.
      </span>
    </label>
    <fieldset class="mb-4">
      <legend class="mb-1 text-meta text-fg-2">Or someone already named</legend>
      {#if people.status === 'loading'}
        <Skeleton lines={3} />
      {:else if people.status === 'failed'}
        <p class="text-body text-danger-text" role="alert">
          The people could not be read. {apiErrorText(people.error)}
        </p>
      {:else if people.items.length === 0}
        <p class="text-body text-fg-3">No one is named yet. Type a name above.</p>
      {:else}
        <div class="flex max-h-60 flex-col gap-1 overflow-y-auto" role="radiogroup">
          {#each people.items as p (p.person_id)}
            <label
              class="flex shrink-0 items-center gap-3 rounded-card p-2 hover:bg-surface-2 touch:min-h-11"
            >
              <input
                type="radio"
                name="drawn-person"
                value={p.person_id}
                checked={chosen === p.person_id}
                onchange={() => {
                  chosen = p.person_id;
                  name = '';
                }}
              />
              <FaceImage
                url={p.cover_url}
                size={64}
                class="size-8 shrink-0 rounded-full"
              />
              <span class="min-w-0 truncate text-body text-fg-1">{p.name}</span>
            </label>
          {/each}
        </div>
        {#if people.nextCursor !== null}
          <InfiniteFooter
            shown={people.items.length}
            total={people.total}
            capped={people.totalCapped}
            unknown={people.totalUnknown}
            noun="people"
            loading={people.moreBusy}
            error={people.moreError}
            testid="draw-more"
            onmore={() => people.more()}
          />
        {/if}
      {/if}
    </fieldset>
    {#if error}
      <p class="mb-3 text-body text-danger-text" role="alert" data-testid="draw-error">
        {error}
      </p>
    {/if}
    <div class="flex justify-end gap-2">
      <Button disabled={busy} onclick={onclose}>Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        loading={busy}
        disabled={!ready}
        disabledReason="Choose a person or type a name"
        data-testid="draw-save"
      >
        Save face
      </Button>
    </div>
  </form>
</Modal>
