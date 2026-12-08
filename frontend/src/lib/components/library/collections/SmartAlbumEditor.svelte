<script lang="ts">
  /**
   * Makes or edits a smart album (or a saved search): a name, the rule builder on the served
   * schema, and a live preview of what the rule matches now (the served count and first
   * photos of the unsaved rule). Save is offered only for a complete rule; the server's own
   * sentence is shown when it refuses one.
   */
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    LibraryRule,
    RulePreview,
    RuleSchema,
    SmartAlbum,
  } from '$contracts/ts/libraryWire';
  import { resolveApiUrl } from '$lib/api';
  import { apiErrorText } from '$lib/api_errors';
  import {
    createSmartAlbum,
    getRuleSchema,
    previewRule,
    saveSmartAlbum,
  } from '$lib/api_libraryCollections';
  import { plural } from '$lib/format/plural';
  import { placeholderUrl } from '$lib/library/placeholder';
  import RuleGroupView from './RuleGroupView.svelte';
  import RulePresets from './RulePresets.svelte';
  import { emptyRule, isComplete } from './ruleModel';

  type SmartAlbumKind = SmartAlbum['kind'];

  interface Props {
    /** The album being edited; left out to make a new one. */
    smartAlbum?: SmartAlbum;
    /** A preset to start from (the palette's "New smart album: ..." commands). */
    presetId?: string | null;
    oncancel: () => void;
    onsaved: (album: SmartAlbum) => void;
  }
  let { smartAlbum, presetId = null, oncancel, onsaved }: Props = $props();

  const PREVIEW_DELAY_MS = 400;

  let schemaStatus = $state<'loading' | 'ready' | 'failed'>('loading');
  let schemaError = $state<unknown>(null);
  let schema = $state<RuleSchema | null>(null);
  // svelte-ignore state_referenced_locally
  let title = $state(smartAlbum?.title ?? '');
  // svelte-ignore state_referenced_locally
  let kind = $state<SmartAlbumKind>(smartAlbum?.kind ?? 'smart_album');
  // svelte-ignore state_referenced_locally
  let pinned = $state(smartAlbum?.pinned ?? false);
  // svelte-ignore state_referenced_locally
  let rule = $state<LibraryRule | null>(smartAlbum?.rule ?? null);
  let preview = $state<RulePreview | null>(null);
  let previewError = $state<string | null>(null);
  let previewing = $state(false);
  let saving = $state(false);
  let saveError = $state<string | null>(null);

  async function loadSchema(signal?: AbortSignal): Promise<void> {
    schemaStatus = 'loading';
    try {
      schema = await getRuleSchema(signal);
      rule ??= emptyRule(schema);
      schemaStatus = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      schemaError = e;
      schemaStatus = 'failed';
    }
  }

  $effect(() => {
    const ctrl = new AbortController();
    void loadSchema(ctrl.signal);
    return () => ctrl.abort();
  });

  const complete = $derived(rule !== null && isComplete(rule));

  $effect(() => {
    const current = rule;
    if (!current || !isComplete(current)) {
      preview = null;
      previewError = null;
      return;
    }
    const ctrl = new AbortController();
    previewing = true;
    const timer = setTimeout(() => {
      previewRule({ rule: current }, ctrl.signal).then(
        (p) => {
          preview = p;
          previewError = null;
          previewing = false;
        },
        (e) => {
          if (ctrl.signal.aborted) return;
          preview = null;
          previewError = apiErrorText(e);
          previewing = false;
        },
      );
    }, PREVIEW_DELAY_MS);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  });

  async function save(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (saving || !rule || !complete || title.trim() === '') return;
    saving = true;
    saveError = null;
    const body = { title: title.trim(), kind, rule, pinned };
    try {
      onsaved(
        smartAlbum
          ? await saveSmartAlbum(smartAlbum.smart_album_id, body)
          : await createSmartAlbum(body),
      );
    } catch (err) {
      saveError = apiErrorText(err);
    } finally {
      saving = false;
    }
  }
</script>

<form onsubmit={save} class="flex flex-col gap-4" data-testid="smart-album-editor">
  <label class="block max-w-md text-body">
    <span class="mb-1 block text-meta text-fg-2">Name</span>
    <input
      class="input w-full"
      type="text"
      bind:value={title}
      maxlength="200"
      required
      data-testid="smart-album-title"
    />
  </label>

  <div class="flex flex-wrap items-start gap-x-8 gap-y-4">
    <div class="flex max-w-xs flex-col gap-1">
      <Segmented
        label="Kind"
        showLabel
        value={kind}
        onchange={(v) => (kind = v as SmartAlbumKind)}
        options={[
          { value: 'smart_album', label: 'Smart album' },
          { value: 'saved_search', label: 'Saved search' },
        ]}
      />
      <p class="text-caption text-fg-3" data-testid="smart-album-kind-help">
        Choose how this rule is listed: as a smart album, or as a search you can run
        again.
      </p>
    </div>
    <div class="flex max-w-xs flex-col gap-1">
      <Button
        icon="pin"
        aria-pressed={pinned}
        onclick={() => (pinned = !pinned)}
        data-testid="smart-album-pinned"
      >
        Pin this album
      </Button>
      <p class="text-caption text-fg-3" data-testid="smart-album-pinned-help">
        A pinned album comes first in the list.
      </p>
    </div>
  </div>

  <section aria-labelledby="rule-heading" class="flex flex-col gap-2">
    <h2 id="rule-heading" class="text-title font-semibold text-fg-1">Rule</h2>
    {#if !smartAlbum}
      <RulePresets
        initialId={presetId}
        onpick={(preset) => {
          rule = preset.rule;
          if (title.trim() === '') title = preset.title;
        }}
      />
    {/if}
    <p class="text-meta text-fg-2">
      The album fills itself with every photo that matches. It stays up to date as your
      library changes.
    </p>
    {#if schemaStatus === 'loading'}
      <div data-testid="rule-loading"><Skeleton lines={4} /></div>
    {:else if schemaStatus === 'failed'}
      <ErrorState
        title="The rule builder did not load"
        error={schemaError}
        onretry={() => void loadSchema()}
      />
    {:else if schema && rule}
      <RuleGroupView {rule} {schema} path={[]} onchange={(next) => (rule = next)} />
    {/if}
  </section>

  <!-- The preview waits for the rule builder: there is nothing to preview, or to fill in, until
       the rules have loaded. -->
  {#if schema && rule}
    <section aria-labelledby="preview-heading" class="flex flex-col gap-2">
      <h2 id="preview-heading" class="text-title font-semibold text-fg-1">Preview</h2>
      {#if !complete}
        <p class="text-body text-fg-2" data-testid="preview-incomplete">
          Fill in every test to see which photos match.
        </p>
      {:else if previewError}
        <p class="text-body text-danger-text" role="alert" data-testid="preview-error">
          {previewError}
        </p>
      {:else if previewing && !preview}
        <div data-testid="preview-loading"><Skeleton lines={2} /></div>
      {:else if preview}
        <p class="text-body text-fg-1 tabular-nums" data-testid="preview-count">
          Matches {preview.count_capped
            ? `${preview.count.toLocaleString()}+ photos`
            : plural(preview.count, 'photo')}
        </p>
        {#if preview.photos.length === 0}
          <p class="text-body text-fg-2">No photo matches this rule yet.</p>
        {:else}
          <ul class="flex flex-wrap gap-1" data-testid="preview-photos">
            {#each preview.photos.slice(0, 12) as p (p.image_id)}
              <li>
                <img
                  src={resolveApiUrl(p.thumbnail_url)}
                  alt={p.alt}
                  loading="lazy"
                  class="size-16 rounded-control bg-surface-2 bg-cover bg-center object-cover"
                  style:background-image={placeholderUrl(p.thumbhash)
                    ? `url(${placeholderUrl(p.thumbhash)})`
                    : undefined}
                />
              </li>
            {/each}
          </ul>
        {/if}
      {/if}
    </section>
  {/if}

  {#if saveError}
    <p class="text-body text-danger-text" role="alert" data-testid="save-error">
      {saveError}
    </p>
  {/if}
  <div class="flex flex-wrap gap-2">
    <Button
      type="submit"
      variant="primary"
      loading={saving}
      disabled={!complete || title.trim() === ''}
      title={!complete
        ? 'Fill in every test first'
        : title.trim() === ''
          ? 'Give the album a name first'
          : undefined}
      data-testid="save-smart-album"
    >
      {smartAlbum ? 'Save changes' : 'Create smart album'}
    </Button>
    <Button onclick={oncancel} data-testid="cancel-edit">Cancel</Button>
  </div>
</form>
