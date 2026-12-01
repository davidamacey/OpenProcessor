<script lang="ts">
  /**
   * The editors of one target: when it runs (time zone, hour, how often), how many copies are
   * kept, how often a copy is checked, and what is copied. Only the fields that changed are
   * sent; the server's refusal is shown as served. The time-zone list is the served one.
   */
  import Button from '$components/ui/Button.svelte';
  import type { BackupTarget, BackupTargetPatch } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { maintenance } from '$stores/maintenance.svelte';

  interface Props {
    target: BackupTarget;
    timeZones: string[];
    onsave: (patch: Partial<BackupTargetPatch>) => Promise<void>;
  }
  let { target, timeZones, onsave }: Props = $props();

  type NumberKey =
    | 'schedule_hour'
    | 'every_hours'
    | 'keep_daily'
    | 'keep_weekly'
    | 'keep_monthly'
    | 'verify_every_days';
  type FlagKey =
    | 'enabled'
    | 'include_originals'
    | 'include_state_files'
    | 'include_promoted_models'
    | 'include_install_files';

  const NUMBERS: { key: NumberKey; id: string; label: string; help?: string }[] = [
    {
      key: 'schedule_hour',
      id: 'hour',
      label: 'Hour the backup starts',
      help: 'A whole hour of the day, in the time zone above.',
    },
    { key: 'every_hours', id: 'every-hours', label: 'Back up at least every (hours)' },
    { key: 'keep_daily', id: 'keep-daily', label: 'Daily copies to keep' },
    { key: 'keep_weekly', id: 'keep-weekly', label: 'Weekly copies to keep' },
    { key: 'keep_monthly', id: 'keep-monthly', label: 'Monthly copies to keep' },
    { key: 'verify_every_days', id: 'verify-days', label: 'Check a copy every (days)' },
  ];
  const FLAGS: { key: FlagKey; id: string; label: string }[] = [
    { key: 'include_originals', id: 'originals', label: 'Photos you uploaded' },
    {
      key: 'include_state_files',
      id: 'state-files',
      label: 'Training runs and imported files',
    },
    { key: 'include_promoted_models', id: 'promoted-models', label: 'Promoted models' },
    {
      key: 'include_install_files',
      id: 'install-files',
      label: 'Settings files of this install',
    },
  ];

  function served(t: BackupTarget): {
    numbers: Record<NumberKey, number>;
    flags: Record<FlagKey, boolean>;
    zone: string;
  } {
    return {
      zone: t.schedule.time_zone,
      numbers: {
        schedule_hour: t.schedule.schedule_hour,
        every_hours: t.schedule.every_hours,
        keep_daily: t.retention.keep_daily,
        keep_weekly: t.retention.keep_weekly,
        keep_monthly: t.retention.keep_monthly,
        verify_every_days: t.verify_every_days,
      },
      flags: {
        enabled: t.enabled,
        include_originals: t.includes.originals,
        include_state_files: t.includes.state_files,
        include_promoted_models: t.includes.promoted_models,
        include_install_files: t.includes.install_files,
      },
    };
  }

  function fresh() {
    const s = served(target);
    return {
      zone: s.zone,
      numbers: Object.fromEntries(
        Object.entries(s.numbers).map(([k, v]) => [k, String(v)]),
      ) as Record<NumberKey, string>,
      flags: { ...s.flags },
    };
  }

  let draft = $state(fresh());
  let busy = $state(false);
  let error = $state<string | null>(null);

  const zoneError = $derived(
    timeZones.includes(draft.zone) ? null : 'Choose a time zone from the list.',
  );
  const numberErrors = $derived(
    Object.fromEntries(
      NUMBERS.map(({ key }) => [
        key,
        /^\d+$/.test(String(draft.numbers[key])) ? null : 'Enter a whole number.',
      ]),
    ) as Record<NumberKey, string | null>,
  );
  const patch = $derived.by(() => {
    const now = served(target);
    const out: Record<string, unknown> = {};
    if (draft.zone !== now.zone) out.time_zone = draft.zone;
    for (const { key } of NUMBERS) {
      if (String(draft.numbers[key]) !== String(now.numbers[key]))
        out[key] = Number(draft.numbers[key]);
    }
    for (const { key } of FLAGS) {
      if (draft.flags[key] !== now.flags[key]) out[key] = draft.flags[key];
    }
    if (draft.flags.enabled !== now.flags.enabled) out.enabled = draft.flags.enabled;
    return out as Partial<BackupTargetPatch>;
  });
  const dirty = $derived(Object.keys(patch).length > 0);
  const invalid = $derived(
    zoneError !== null || Object.values(numberErrors).some(Boolean),
  );
  const open = $derived(maintenance.state.level === 'off');

  async function save(): Promise<void> {
    if (busy || !dirty || invalid || !open) return;
    busy = true;
    error = null;
    try {
      await onsave(patch);
    } catch (e) {
      error = apiErrorText(e);
    } finally {
      busy = false;
    }
  }

  function discard(): void {
    draft = fresh();
    error = null;
  }
</script>

<div class="flex flex-col gap-4" data-testid="target-settings">
  <label class="flex items-center gap-2 text-body text-fg-1 touch:min-h-11">
    <input
      type="checkbox"
      data-testid="settings-enabled"
      bind:checked={draft.flags.enabled}
    />
    Back up on schedule
  </label>

  <label class="block text-body">
    <span class="mb-1 block text-meta text-fg-2">Time zone</span>
    <input
      class="input w-full max-w-sm touch:min-h-11"
      type="text"
      list="backup-time-zones-{target.target_id}"
      autocomplete="off"
      data-testid="settings-time-zone"
      bind:value={draft.zone}
    />
    <datalist id="backup-time-zones-{target.target_id}">
      {#each timeZones as zone (zone)}
        <option value={zone}></option>
      {/each}
    </datalist>
    {#if zoneError}
      <span class="mt-1 block text-caption text-danger-text" role="alert">
        {zoneError}
      </span>
    {/if}
  </label>

  <div class="grid gap-4 sm:grid-cols-2">
    {#each NUMBERS as field (field.key)}
      <label class="block text-body">
        <span class="mb-1 block text-meta text-fg-2">{field.label}</span>
        <input
          class="input w-full tabular-nums touch:min-h-11"
          type="number"
          inputmode="numeric"
          data-testid="settings-{field.id}"
          bind:value={draft.numbers[field.key]}
        />
        {#if field.help}
          <span class="mt-1 block text-caption text-fg-3">{field.help}</span>
        {/if}
        {#if numberErrors[field.key]}
          <span class="mt-1 block text-caption text-danger-text" role="alert">
            {numberErrors[field.key]}
          </span>
        {/if}
      </label>
    {/each}
  </div>

  <fieldset class="flex flex-col gap-1">
    <legend class="mb-1 text-meta text-fg-2">What is copied</legend>
    {#each FLAGS as field (field.key)}
      <label class="flex items-center gap-2 text-body text-fg-1 touch:min-h-11">
        <input
          type="checkbox"
          data-testid="settings-{field.id}"
          bind:checked={draft.flags[field.key]}
        />
        {field.label}
      </label>
    {/each}
  </fieldset>

  {#if error}
    <p class="text-body text-danger-text" role="alert" data-testid="settings-error">
      {error}
    </p>
  {/if}
  <div class="flex flex-wrap gap-2">
    <Button
      variant="primary"
      class="touch:min-h-11"
      loading={busy}
      disabled={!dirty || invalid || !open}
      disabledReason={open
        ? 'There are no valid changes to save.'
        : maintenance.state.message}
      data-testid="settings-save"
      onclick={() => void save()}
    >
      Save changes
    </Button>
    {#if dirty}
      <Button
        class="touch:min-h-11"
        disabled={busy}
        data-testid="settings-discard"
        onclick={discard}
      >
        Discard
      </Button>
    {/if}
  </div>
</div>
