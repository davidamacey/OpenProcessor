<script lang="ts">
  /**
   * Makes or edits a rule: a name, the moment it looks at a photo, the filter in the rule builder,
   * and what it does (actions from the closed list; an album or a keyword where the action needs
   * one). The server counts how many photos the rule would act on now before it is saved. Save is
   * offered for a complete rule; a refusal is shown in the server's words.
   */
  import { untrack } from 'svelte';
  import RuleGroupView from '$components/library/collections/RuleGroupView.svelte';
  import { emptyRule, isComplete } from '$components/library/collections/ruleModel';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    Album,
    Automation,
    AutomationOption,
    RuleSchema,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getRuleSchema, listAlbums } from '$lib/api_libraryCollections';
  import { putAutomation } from '$lib/api_libraryTidy';
  import {
    actionComplete,
    bodyOf,
    draftOf,
    newAction,
    newDraft,
    withKind,
    type Draft,
  } from './automationDraft';
  import { RulePreview } from './rulePreview.svelte';

  interface Props {
    /** The rule's id: the one being edited, or a fresh one for a new rule. */
    ruleId: string;
    /** The rule being edited; left out to make a new one. */
    rule?: Automation;
    /** The triggers and actions the server lists, with their words, and the most actions a rule holds. */
    options: {
      triggers: AutomationOption[];
      actions: AutomationOption[];
      maxActions: number;
    };
    oncancel: () => void;
    onsaved: (rule: Automation) => void;
  }
  let { ruleId, rule, options, oncancel, onsaved }: Props = $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let loadError = $state<unknown>(null);
  let schema = $state.raw<RuleSchema | null>(null);
  let albums = $state.raw<Album[]>([]);
  let draft = $state<Draft | null>(null);
  let saving = $state(false);
  let saveError = $state<string | null>(null);
  let attempt = $state(0);

  $effect(() => {
    void attempt;
    const ctrl = new AbortController();
    untrack(() => (status = 'loading'));
    Promise.all([getRuleSchema(ctrl.signal), listAlbums(null, ctrl.signal)]).then(
      ([got, list]) => {
        schema = got;
        albums = list.albums;
        draft ??= rule ? draftOf(rule) : newDraft(emptyRule(got), options);
        status = 'ready';
      },
      (e) => {
        if (ctrl.signal.aborted) return;
        loadError = e;
        status = 'failed';
      },
    );
    return () => ctrl.abort();
  });

  const complete = $derived(
    draft !== null &&
      draft.title.trim() !== '' &&
      isComplete(draft.filter) &&
      draft.actions.length > 0 &&
      draft.actions.every(actionComplete),
  );
  const why = $derived(
    draft === null || complete
      ? undefined
      : draft.title.trim() === ''
        ? 'Give the rule a name first'
        : 'Fill in every test and action first',
  );

  const preview = new RulePreview();
  $effect(() => {
    preview.watch(ruleId, draft !== null && complete ? bodyOf(draft) : null);
    return () => preview.stop();
  });

  async function save(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (saving || !draft || !complete) return;
    saving = true;
    saveError = null;
    try {
      onsaved(await putAutomation(ruleId, bodyOf(draft)));
    } catch (err) {
      saveError = apiErrorText(err);
    } finally {
      saving = false;
    }
  }
</script>

{#if status === 'loading'}
  <div data-testid="rule-editor-loading"><Skeleton lines={6} /></div>
{:else if status === 'failed' || !draft || !schema}
  <ErrorState
    title="The rule builder did not load"
    error={loadError}
    onretry={() => attempt++}
  />
{:else}
  <form onsubmit={save} class="flex flex-col gap-5" data-testid="rule-editor">
    <label class="block max-w-md text-body">
      <span class="mb-1 block text-meta text-fg-2">Name</span>
      <input
        class="input w-full"
        type="text"
        maxlength="200"
        required
        bind:value={draft.title}
        data-testid="rule-title"
      />
    </label>

    <label class="flex items-center gap-2 text-body text-fg-1 touch:min-h-11">
      <input type="checkbox" bind:checked={draft.enabled} data-testid="rule-enabled" />
      The rule is on
    </label>

    <section class="flex flex-col gap-2" aria-labelledby="rule-when">
      <h2 id="rule-when" class="text-title font-semibold text-fg-1">When</h2>
      <label class="block max-w-md text-body">
        <span class="mb-1 block text-meta text-fg-2">The rule looks at a photo</span>
        <select
          class="select w-full"
          bind:value={draft.trigger}
          data-testid="rule-trigger"
        >
          {#each options.triggers as t (t.kind)}
            <option value={t.kind}>{t.label}</option>
          {/each}
        </select>
      </label>
    </section>

    <section class="flex flex-col gap-2" aria-labelledby="rule-which">
      <h2 id="rule-which" class="text-title font-semibold text-fg-1">Which photos</h2>
      <p class="text-meta text-fg-2">
        The rule only acts on photos that match. It never acts on a photo you excluded.
      </p>
      <RuleGroupView
        rule={draft.filter}
        {schema}
        path={[]}
        onchange={(next) => (draft!.filter = next)}
      />
    </section>

    <section class="flex flex-col gap-2" aria-labelledby="rule-what">
      <h2 id="rule-what" class="text-title font-semibold text-fg-1">What it does</h2>
      <ul class="flex flex-col gap-2">
        {#each draft.actions as action, i (i)}
          <li class="flex flex-wrap items-end gap-2" data-testid="rule-action">
            <label class="text-body">
              <span class="mb-1 block text-meta text-fg-2">Action {i + 1}</span>
              <select
                class="select"
                value={action.kind}
                data-testid="rule-action-kind"
                onchange={(e) =>
                  (draft!.actions[i] = withKind(action, e.currentTarget.value))}
              >
                {#each options.actions as a (a.kind)}
                  <option value={a.kind}>{a.label}</option>
                {/each}
              </select>
            </label>
            {#if action.kind === 'add_to_album'}
              <label class="text-body">
                <span class="mb-1 block text-meta text-fg-2">Album</span>
                <select
                  class="select"
                  bind:value={draft.actions[i]!.album_id}
                  data-testid="rule-action-album"
                >
                  <option value={null}>Choose an album</option>
                  {#each albums as a (a.album_id)}
                    <option value={a.album_id}>{a.title}</option>
                  {/each}
                </select>
              </label>
            {:else if action.kind === 'add_keyword'}
              <label class="text-body">
                <span class="mb-1 block text-meta text-fg-2">Keyword</span>
                <input
                  class="input"
                  type="text"
                  maxlength="500"
                  value={action.keyword ?? ''}
                  data-testid="rule-action-keyword"
                  oninput={(e) => (draft!.actions[i]!.keyword = e.currentTarget.value)}
                />
              </label>
            {/if}
            {#if draft.actions.length > 1}
              <Button
                variant="ghost"
                icon="x"
                aria-label="Remove action {i + 1}"
                class="touch:min-h-11"
                data-testid="rule-action-remove"
                onclick={() => draft!.actions.splice(i, 1)}
              />
            {/if}
          </li>
        {/each}
      </ul>
      <div>
        <Button
          icon="plus"
          class="touch:min-h-11"
          disabled={draft.actions.length >= options.maxActions}
          disabledReason="A rule has at most {options.maxActions} actions"
          data-testid="rule-action-add"
          onclick={() => draft!.actions.push(newAction(options.actions[0]!.kind))}
        >
          Add an action
        </Button>
      </div>
    </section>

    <section class="flex flex-col gap-1" aria-labelledby="rule-preview-heading">
      <h2 id="rule-preview-heading" class="text-title font-semibold text-fg-1">
        Preview
      </h2>
      {#if !complete}
        <p class="text-body text-fg-2" data-testid="rule-preview-incomplete">
          Fill in the name, every test and every action to see how many photos the rule
          would act on.
        </p>
      {:else if preview.error}
        <p
          class="text-body text-danger-text"
          role="alert"
          data-testid="rule-preview-error"
        >
          {preview.error}
        </p>
      {:else if preview.busy && !preview.result}
        <div data-testid="rule-preview-loading"><Skeleton lines={1} /></div>
      {:else if preview.result}
        <p class="text-body tabular-nums text-fg-1" data-testid="rule-preview">
          {preview.result.sentence}
        </p>
      {/if}
    </section>

    {#if saveError}
      <p class="text-body text-danger-text" role="alert" data-testid="rule-save-error">
        {saveError}
      </p>
    {/if}
    <div class="flex flex-wrap gap-2">
      <Button
        type="submit"
        variant="primary"
        class="touch:min-h-11"
        loading={saving}
        disabled={!complete}
        disabledReason={why}
        data-testid="rule-save"
      >
        {rule ? 'Save changes' : 'Create rule'}
      </Button>
      <Button class="touch:min-h-11" data-testid="rule-cancel" onclick={oncancel}>
        Cancel
      </Button>
    </div>
  </form>
{/if}
