<script lang="ts">
  /**
   * Add and remove keywords on one photo or video, or a selection. A keyword is a path such as
   * `Travel/Portugal`; the library's own keywords are suggested while one is typed. The photo's
   * current keywords can each be marked for removal. The server's dry run says what changes
   * before anything is written.
   */
  import { untrack } from 'svelte';
  import EditDialog from '$components/library/viewer/EditDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { Keyword } from '$contracts/ts/libraryWire';
  import { getKeywords, postKeywords } from '$lib/api_libraryMetadata';
  import { EditSession } from '$lib/library/metadataEdit.svelte';
  import type { MediaNoun } from '$lib/library/mediaKind';

  interface Props {
    mediaIds: string[];
    /** The keyword paths the photo has now (one photo); none for a selection. */
    current?: string[];
    /** What the opened item is called in the sentences; a selection says "photo". */
    noun?: MediaNoun;
    onclose: () => void;
    onchanged: () => void;
  }
  let { mediaIds, current = [], noun = 'photo', onclose, onchanged }: Props = $props();

  let draft = $state('');
  let added = $state<string[]>([]);
  let removed = $state<string[]>([]);
  let library = $state.raw<Keyword[]>([]);
  const session = new EditSession();

  // Suggestions are an extra: without them a keyword can still be typed in full.
  $effect(() => {
    const ctrl = new AbortController();
    getKeywords(ctrl.signal).then(
      (tree) => (library = tree.keywords),
      () => (library = []),
    );
    return () => ctrl.abort();
  });

  const suggestions = $derived.by(() => {
    const q = draft.trim().toLowerCase();
    if (!q) return [];
    return library
      .filter(
        (k) =>
          k.path.toLowerCase().includes(q) &&
          !added.includes(k.path) &&
          !current.includes(k.path),
      )
      .slice(0, 6);
  });

  function add(path: string): void {
    const clean = path
      .split('/')
      .map((part) => part.trim())
      .filter(Boolean)
      .join('/');
    if (!clean || added.includes(clean)) return;
    if (current.includes(clean)) {
      removed = removed.filter((p) => p !== clean);
    } else {
      added = [...added, clean];
    }
    draft = '';
  }

  function toggleRemoved(path: string): void {
    removed = removed.includes(path)
      ? removed.filter((p) => p !== path)
      : [...removed, path];
  }

  const changes = $derived(added.length + removed.length);
  const request = $derived(
    changes > 0
      ? { selection: { media_ids: mediaIds, filter: null }, add: added, remove: removed }
      : null,
  );

  $effect(() => {
    const req = request;
    untrack(() => {
      if (req) session.schedule((dry) => postKeywords({ ...req, dry_run: dry }));
      else session.reset();
    });
    return () => session.reset();
  });

  async function apply(): Promise<void> {
    const req = request;
    if (!req) return;
    const ok = await session.apply(
      (dry) => postKeywords({ ...req, dry_run: dry }),
      (n) => `Keywords changed for ${n}`,
      onchanged,
    );
    if (ok) onclose();
  }

  function onkeydown(e: KeyboardEvent): void {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    add(draft);
  }
</script>

<EditDialog
  title="Edit keywords"
  help="Add keywords to organize {noun}s, or take some away. Nothing is written until you apply."
  {session}
  applyLabel="Apply keywords"
  valid={request !== null}
  idleText="Add or remove a keyword to see what this will change."
  disabledReason="Add or remove a keyword first"
  onapply={() => void apply()}
  {onclose}
>
  {#if current.length > 0}
    <div>
      <p class="mb-1 text-meta text-fg-2">Keywords on this {noun}</p>
      <ul class="flex flex-wrap gap-1.5" data-testid="keywords-current">
        {#each current as path (path)}
          {@const out = removed.includes(path)}
          <li>
            <Button
              size="sm"
              variant={out ? 'danger' : 'secondary'}
              icon={out ? 'undo-2' : 'x'}
              aria-pressed={out}
              title={out ? 'Keep this keyword' : 'Remove this keyword'}
              data-testid="keyword-toggle"
              onclick={() => toggleRemoved(path)}
            >
              <span class={out ? 'line-through' : ''}>{path}</span>
            </Button>
          </li>
        {/each}
      </ul>
    </div>
  {/if}

  <div>
    <label class="text-meta text-fg-2" for="keyword-draft">Add a keyword</label>
    <div class="mt-1 flex gap-2">
      <input
        id="keyword-draft"
        class="input min-w-0 flex-1"
        type="text"
        autocomplete="off"
        placeholder="Travel/Portugal"
        aria-describedby="keyword-help"
        data-testid="keyword-input"
        bind:value={draft}
        {onkeydown}
      />
      <Button
        icon="plus"
        disabled={draft.trim() === ''}
        title={draft.trim() === '' ? 'Type a keyword first' : undefined}
        data-testid="keyword-add"
        onclick={() => add(draft)}
      >
        Add
      </Button>
    </div>
    <p id="keyword-help" class="mt-1 text-meta text-fg-3">
      Use a slash to put one inside another, like Travel/Portugal.
    </p>
    {#if suggestions.length > 0}
      <ul
        class="mt-2 flex flex-wrap gap-1.5"
        aria-label="Suggestions"
        data-testid="keyword-suggestions"
      >
        {#each suggestions as k (k.keyword_id)}
          <li>
            <Button size="sm" variant="ghost" icon="keyword" onclick={() => add(k.path)}>
              {k.path}
              <span class="text-fg-3 tabular-nums">{k.count.toLocaleString()}</span>
            </Button>
          </li>
        {/each}
      </ul>
    {/if}
  </div>

  {#if added.length > 0}
    <div>
      <p class="mb-1 text-meta text-fg-2">To add</p>
      <ul class="flex flex-wrap gap-1.5" data-testid="keywords-added">
        {#each added as path (path)}
          <li class="chip chip-accent">
            <Icon name="keyword" size={12} />{path}
            <button
              type="button"
              class="-my-1 -mr-1.5 grid size-6 place-items-center rounded-chip hover:text-fg-1"
              aria-label="Do not add {path}"
              title="Do not add {path}"
              onclick={() => (added = added.filter((p) => p !== path))}
            >
              <Icon name="x" size={12} />
            </button>
          </li>
        {/each}
      </ul>
    </div>
  {/if}
</EditDialog>
