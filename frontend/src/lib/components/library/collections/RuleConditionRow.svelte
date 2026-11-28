<script lang="ts">
  /**
   * One test of a rule: a field, an operator the schema lists for it and a value in the form
   * the field's kind needs (yes or no, a number, a word, a list of words with the served
   * choices as suggestions, or a date range).
   */
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import type { RuleCondition, RuleFieldSpec } from '$contracts/ts/libraryWire';
  import { apiFetch } from '$lib/api';
  import { opLabel } from './ruleLabels';

  interface Props {
    condition: RuleCondition;
    fields: readonly RuleFieldSpec[];
    /** A short name for this test in labels, such as "Test 2". */
    name: string;
    /** Whether the test can be taken out (the last one of a rule cannot). */
    removable: boolean;
    onfield: (spec: RuleFieldSpec) => void;
    onop: (op: string) => void;
    onvalue: (value: RuleCondition['value']) => void;
    onremove: () => void;
  }
  let { condition, fields, name, removable, onfield, onop, onvalue, onremove }: Props =
    $props();

  const spec = $derived(fields.find((f) => f.field === condition.field));
  let draft = $state('');
  let choices = $state<string[]>([]);

  $effect(() => {
    const url = spec?.value_source_url;
    const field = spec?.field;
    choices = [];
    if (!url || !field) return;
    let live = true;
    apiFetch<{ fields: Record<string, { value: string }[]> }>(url).then(
      (res) => {
        if (live) choices = (res.fields[field] ?? []).map((v) => v.value);
      },
      // Suggestions are a help: without them the words can still be typed.
      () => undefined,
    );
    return () => {
      live = false;
    };
  });

  const list = $derived(
    Array.isArray(condition.value) ? (condition.value as string[]) : [],
  );
  const listId = $derived(`choices-${name.replaceAll(' ', '-')}`);

  function addWord(): void {
    const word = draft.trim();
    if (word && !list.includes(word)) onvalue([...list, word]);
    draft = '';
  }
</script>

<div class="flex flex-wrap items-start gap-2" data-testid="rule-condition">
  <select
    class="select-sm"
    aria-label="{name}: what to test"
    value={condition.field}
    onchange={(e) => {
      const next = fields.find((f) => f.field === e.currentTarget.value);
      if (next) onfield(next);
    }}
  >
    {#each fields as f (f.field)}
      <option value={f.field}>{f.label}</option>
    {/each}
  </select>
  <select
    class="select-sm"
    aria-label="{name}: how to test it"
    value={condition.op}
    onchange={(e) => onop(e.currentTarget.value)}
  >
    {#each spec?.operators ?? [condition.op] as op (op)}
      <option value={op}>{opLabel(op)}</option>
    {/each}
  </select>

  {#if spec?.value_kind === 'bool'}
    <select
      class="select-sm"
      aria-label="{name}: value"
      value={String(condition.value)}
      onchange={(e) => onvalue(e.currentTarget.value === 'true')}
    >
      <option value="true">Yes</option>
      <option value="false">No</option>
    </select>
  {:else if spec?.value_kind === 'number'}
    <input
      class="input-sm w-28"
      type="number"
      aria-label="{name}: value"
      value={condition.value as number}
      oninput={(e) => onvalue(e.currentTarget.valueAsNumber || 0)}
    />
  {:else if spec?.value_kind === 'date_range'}
    <!-- One unit, so a narrow screen never leaves the word "to" alone at the end of a line. -->
    <div class="flex items-center gap-2" data-testid="rule-date-range">
      <input
        class="input-sm min-w-0 flex-1"
        type="date"
        aria-label="{name}: from"
        value={list[0] ?? ''}
        oninput={(e) => onvalue([e.currentTarget.value, list[1] ?? ''])}
      />
      <span class="text-meta text-fg-2">to</span>
      <input
        class="input-sm min-w-0 flex-1"
        type="date"
        aria-label="{name}: to"
        value={list[1] ?? ''}
        oninput={(e) => onvalue([list[0] ?? '', e.currentTarget.value])}
      />
    </div>
  {:else if spec?.value_kind === 'string_list'}
    <div class="flex min-w-0 flex-wrap items-center gap-1">
      {#each list as word (word)}
        <Chip
          onremove={() => onvalue(list.filter((w) => w !== word))}
          removeLabel="Remove {word}"
        >
          {word}
        </Chip>
      {/each}
      <input
        class="input-sm w-36"
        type="text"
        list={listId}
        aria-label="{name}: add a value"
        placeholder="Add a value"
        bind:value={draft}
        onkeydown={(e) => {
          if (e.key === 'Enter') {
            e.preventDefault();
            addWord();
          }
        }}
        onchange={addWord}
      />
      <datalist id={listId}>
        {#each choices as c (c)}
          <option value={c}></option>
        {/each}
      </datalist>
    </div>
  {:else}
    <input
      class="input-sm w-48"
      type="text"
      aria-label="{name}: value"
      value={String(condition.value)}
      oninput={(e) => onvalue(e.currentTarget.value)}
    />
  {/if}

  <Button
    size="sm"
    variant="ghost"
    icon="x"
    aria-label="Remove {name}"
    title={removable ? `Remove ${name}` : 'A rule needs at least one test'}
    disabled={!removable}
    onclick={onremove}
  />
</div>
