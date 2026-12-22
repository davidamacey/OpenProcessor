<script lang="ts">
  /**
   * One on-or-off setting: a checkbox with its label and one line of help under it. A change
   * applies at once; the page says what happened and offers Undo.
   */
  import SettingRefusal from '../settings/SettingRefusal.svelte';
  import type { SettingField } from '../settings/settingRefusal';

  interface Props {
    label: string;
    help: string;
    checked: boolean;
    disabled?: boolean;
    testid: string;
    /** The setting it writes: a refused write of it shows under the box. */
    field?: SettingField;
    /** Applies the change; false when it was refused, and the box goes back to what is saved. */
    onchange: (checked: boolean) => Promise<boolean>;
  }
  let {
    label,
    help,
    checked,
    disabled = false,
    testid,
    field,
    onchange,
  }: Props = $props();
  const helpId = $props.id();
</script>

<label class="flex items-start gap-3 py-2 touch:min-h-11">
  <input
    type="checkbox"
    class="mt-1"
    {checked}
    {disabled}
    aria-describedby={helpId}
    data-testid={testid}
    onchange={async (e) => {
      const box = e.currentTarget;
      if (!(await onchange(box.checked))) box.checked = checked;
    }}
  />
  <span class="min-w-0">
    <span class="block text-body text-fg-1">{label}</span>
    <span id={helpId} class="block text-meta text-fg-2">{help}</span>
  </span>
</label>
{#if field}
  <SettingRefusal fields={[field]} />
{/if}
