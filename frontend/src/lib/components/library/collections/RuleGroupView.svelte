<script lang="ts">
  /**
   * One group of a rule: how its tests combine (all, any or none), its tests and nested
   * groups, and the buttons to add either, within the limits the schema serves. Nested groups
   * are this component again, one level in.
   */
  import Button from '$components/ui/Button.svelte';
  import type { LibraryRule, RuleSchema } from '$contracts/ts/libraryWire';
  import RuleConditionRow from './RuleConditionRow.svelte';
  import RuleGroupView from './RuleGroupView.svelte';
  import { MATCHES } from './ruleLabels';
  import {
    addCondition,
    addGroup,
    canAddCondition,
    canAddGroup,
    countConditions,
    groupAt,
    isGroup,
    removeAt,
    setField,
    setMatch,
    setOp,
    setValue,
    type RulePath,
  } from './ruleModel';

  interface Props {
    rule: LibraryRule;
    schema: RuleSchema;
    path: RulePath;
    onchange: (rule: LibraryRule) => void;
  }
  let { rule, schema, path, onchange }: Props = $props();

  const group = $derived(groupAt(rule, path));
  const nested = $derived(path.length > 0);
  const roomForTest = $derived(canAddCondition(rule, schema));
  const roomForGroup = $derived(canAddGroup(rule, path, schema));
  const total = $derived(countConditions(rule));
  const title = $derived(nested ? `Group ${path.map((i) => i + 1).join('.')}` : 'Rule');
</script>

<div
  class="flex flex-col gap-2 {nested
    ? 'rounded-card border border-line bg-surface-1 p-3'
    : ''}"
  data-testid="rule-group"
>
  <div class="flex flex-wrap items-center gap-2">
    <label class="flex items-center gap-2 text-body text-fg-1">
      <span class="text-meta text-fg-2">Photos match</span>
      <select
        class="select-sm"
        aria-label="{title}: how the tests combine"
        value={group.match}
        onchange={(e) => onchange(setMatch(rule, path, e.currentTarget.value))}
      >
        {#each MATCHES as m (m.value)}
          <option value={m.value}>{m.label}</option>
        {/each}
      </select>
    </label>
    {#if nested}
      <span class="grow"></span>
      <Button
        size="sm"
        variant="ghost"
        icon="x"
        aria-label="Remove {title}"
        title="Remove {title}"
        onclick={() => onchange(removeAt(rule, path))}
      />
    {/if}
  </div>

  {#each group.rules as node, i (i)}
    {#if isGroup(node)}
      <RuleGroupView {rule} {schema} path={[...path, i]} {onchange} />
    {:else}
      <RuleConditionRow
        condition={node}
        fields={schema.fields}
        name="Test {[...path, i].map((n) => n + 1).join('.')}"
        removable={total > 1}
        onfield={(spec) => onchange(setField(rule, [...path, i], spec))}
        onop={(op) => onchange(setOp(rule, [...path, i], op))}
        onvalue={(v) => onchange(setValue(rule, [...path, i], v))}
        onremove={() => onchange(removeAt(rule, [...path, i]))}
      />
    {/if}
  {/each}

  <div class="flex flex-wrap items-center gap-2">
    <Button
      size="sm"
      icon="plus"
      disabled={!roomForTest}
      title={roomForTest
        ? undefined
        : `A rule holds at most ${schema.max_conditions} tests`}
      onclick={() => onchange(addCondition(rule, path, schema))}
      data-testid="add-test"
    >
      Add a test
    </Button>
    <Button
      size="sm"
      icon="group"
      disabled={!roomForGroup}
      title={roomForGroup
        ? undefined
        : `Groups go ${schema.max_depth} levels deep at most, and a rule holds at most ${schema.max_conditions} tests`}
      onclick={() => onchange(addGroup(rule, path, schema))}
      data-testid="add-group"
    >
      Add a group
    </Button>
  </div>
</div>
