<script lang="ts">
  import { untrack } from 'svelte';
  /**
   * The new-rule form: what to exclude (a person, an object, text, dates, a date or holiday of
   * every year, a country or an album), how much (the level) and an optional note, with the
   * served preview of what the rule would do beside the Add button. The rule is only saved on
   * Add; the server refuses what it cannot take and its sentence is shown.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import type { ExclusionCreated } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { createExclusion } from '$lib/api_libraryExclusions';
  import {
    exclusionWords,
    type Level,
    type SubjectKind,
  } from '$lib/components/library/exclusions/exclusionWords.svelte';
  import RulePreview from '$lib/components/library/exclusions/RulePreview.svelte';
  import {
    emptyDraft,
    requestOf,
    type Draft,
  } from '$lib/components/library/exclusions/ruleDraft';
  import SubjectFields from '$lib/components/library/exclusions/SubjectFields.svelte';

  interface Props {
    /** The form as it opens: a subject may be filled in already (from a menu entry). */
    initial: Draft;
    onclose: () => void;
    oncreated: (created: ExclusionCreated) => void;
  }
  let { initial, onclose, oncreated }: Props = $props();

  // the form starts at the draft it was opened with and is the person's edit from then on

  let draft = $state<Draft>(untrack(() => initial));
  let busy = $state(false);
  let failure = $state('');

  const request = $derived(requestOf(draft));
  const kindHelp = $derived(exclusionWords.kindHelp(draft.kind));
  const levelHelp = $derived(exclusionWords.levelHelp(draft.level));
  $effect(() => {
    void exclusionWords.ensure();
  });

  function chooseKind(next: string): void {
    // A new kind starts empty: nothing typed for another kind is carried across.
    draft = { ...emptyDraft(next as SubjectKind), level: draft.level, note: draft.note };
  }

  async function add(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (!request || busy) return;
    busy = true;
    failure = '';
    try {
      const created = await createExclusion({
        ...request,
        note: draft.note.trim() || null,
      });
      oncreated(created);
    } catch (err) {
      failure = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<Modal
  label="New exclusion rule"
  onclose={busy ? undefined : onclose}
  panelClass="max-h-[90vh] w-full max-w-xl overflow-y-auto rounded-lg border border-line bg-surface-0 p-5 shadow-2xl"
>
  <h3 class="mb-1 text-title font-semibold text-fg-1">New exclusion rule</h3>
  <p class="mb-3 text-meta text-fg-3">
    Your files are never changed. A rule only decides where photos show up.
  </p>
  <form onsubmit={add} class="flex flex-col gap-4">
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">What to exclude</span>
      <select
        class="select w-full touch:min-h-11"
        value={draft.kind}
        onchange={(e) => chooseKind(e.currentTarget.value)}
        data-testid="rule-kind"
      >
        {#each exclusionWords.kinds as k (k.value)}
          <option value={k.value}>{k.label}</option>
        {/each}
      </select>
      {#if kindHelp}<span class="mt-1 block text-caption text-fg-3">{kindHelp}</span>{/if}
    </label>

    {#key draft.kind}
      <div class="flex flex-col gap-3" data-testid="rule-subject">
        <SubjectFields bind:draft />
      </div>
    {/key}

    <div>
      <Segmented
        label="How much to exclude"
        showLabel
        value={draft.level}
        options={exclusionWords.levels.map((l) => ({ value: l.value, label: l.label }))}
        onchange={(v) => (draft.level = v as Level)}
      />
      {#if levelHelp}
        <p class="mt-1 text-caption text-fg-3" data-testid="rule-level-help">
          {levelHelp}
        </p>
      {/if}
    </div>

    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Note (optional)</span>
      <textarea
        class="input w-full"
        rows="2"
        maxlength="500"
        bind:value={draft.note}
        data-testid="rule-note"></textarea>
      <span class="mt-1 block text-caption text-fg-3">
        A reminder for yourself of why this rule exists.
      </span>
    </label>

    <RulePreview {request} />

    {#if failure}
      <p class="text-body text-danger-text" role="alert" data-testid="rule-failure">
        {failure}
      </p>
    {/if}
    <div class="flex justify-end gap-2">
      <Button disabled={busy} onclick={onclose} data-testid="rule-cancel">Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        loading={busy}
        disabled={!request}
        title={request ? undefined : 'Fill in what to exclude first'}
        data-testid="rule-add"
      >
        Add rule
      </Button>
    </div>
  </form>
</Modal>
