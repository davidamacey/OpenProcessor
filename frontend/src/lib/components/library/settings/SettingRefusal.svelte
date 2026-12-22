<script lang="ts">
  /** The refusal of a write to any of `fields`, placed straight after the control that wrote it. */
  import Button from '$components/ui/Button.svelte';
  import {
    getSettingRefusal,
    hasSettingRefusal,
    type SettingField,
  } from './settingRefusal';

  interface Props {
    fields: SettingField[];
  }
  let { fields }: Props = $props();

  // A section mounted on its own has no page to hand a refusal down.
  const page = hasSettingRefusal() ? getSettingRefusal() : null;
  const shown = $derived(
    page?.refusal?.fields.some((f) => (fields as string[]).includes(f))
      ? page.refusal.text
      : null,
  );
</script>

{#if shown}
  <p
    class="my-2 flex flex-wrap items-center gap-3 rounded-card border border-danger-line bg-danger-soft px-3 py-2 text-body text-danger-text"
    role="alert"
    data-testid="settings-error"
  >
    {shown}
    <Button size="sm" onclick={() => page?.reload()}>Reload settings</Button>
  </p>
{/if}
