<script lang="ts">
  /** Stands in for a settings section in a test: shows the revision it was given and writes
   *  through the `apply` it was given. */
  import type { SettingsSectionProps } from '$components/library/settings/sectionProps';

  let { settings, apply, busy }: SettingsSectionProps = $props();
</script>

<div data-testid="section-probe" data-busy={busy}>
  <span data-testid="probe-revision">{settings.revision}</span>
  <button
    type="button"
    data-testid="probe-write"
    onclick={() => void apply({ quarantine_days: 45 }, 'Probe written', null)}
  >
    write
  </button>
</div>
