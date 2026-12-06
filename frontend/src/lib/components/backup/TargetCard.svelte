<script lang="ts">
  /**
   * One backup target: the served sentence about its state, when it last ran, was last checked
   * and runs next, what it copies and leaves out, "Back up now", "Check now" and "Check data now", its editors,
   * its recent runs and its restore points. Every sentence is the server's, and so is which act is
   * the main one and why the copies cannot be used now (those acts are off with that reason); only
   * the layout and the labels of the fields are here.
   */
  import { tick } from 'svelte';
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import Card from '$components/ui/Card.svelte';
  import Disclosure from '$components/ui/Disclosure.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { BackupTarget, BackupTargetPatch } from '$contracts/ts/libraryWire';
  import { formatBytes } from '$lib/format/bytes';
  import { formatInstant } from '$lib/format/date';
  import { maintenance } from '$stores/maintenance.svelte';
  import { INCLUDES } from './includeLabels';
  import { TARGET_TONES } from './targetTones';
  import RestorePoints from './RestorePoints.svelte';
  import TargetRuns from './TargetRuns.svelte';
  import TargetSettings from './TargetSettings.svelte';

  interface Props {
    target: BackupTarget;
    timeZones: string[];
    /** The act of this target that is running now, if any. */
    busy: 'run' | 'check' | 'read' | null;
    /** Changes when the copies changed, so the restore points are read again. */
    version: number;
    onrun: (targetId: string) => void;
    oncheck: (targetId: string) => void;
    onread: (targetId: string) => void;
    onsave: (targetId: string, patch: Partial<BackupTargetPatch>) => Promise<void>;
  }
  let { target, timeZones, busy, version, onrun, oncheck, onread, onsave }: Props =
    $props();

  let settingsOpen = $state(false);
  let runsOpen = $state(false);

  const look = $derived(TARGET_TONES[target.tone]);
  const closed = $derived(maintenance.state.level !== 'off');
  const copied = $derived(INCLUDES.filter((i) => i.copied(target)).map((i) => i.label));
  const schedule = $derived(
    `Every ${target.schedule.every_hours} hours from ${String(target.schedule.schedule_hour).padStart(2, '0')}:00 (${target.schedule.time_zone})`,
  );
  const keeps = $derived(
    `${target.retention.keep_daily} daily, ${target.retention.keep_weekly} weekly, ${target.retention.keep_monthly} monthly`,
  );
  const otherBusy = 'Another job of this target is running.';
  const unavailable = $derived(target.copies_unavailable);
  // The reason a copy act is off, in the order a person can act on it: the server is closed, the
  // copies cannot be used, another job runs.
  const copyReason = $derived(
    closed ? maintenance.state.message : (unavailable ?? otherBusy),
  );

  function openRuns(): void {
    runsOpen = true;
    void tick().then(() => runsBox?.scrollIntoView?.({ block: 'nearest' }));
  }
  let runsBox = $state<HTMLElement | null>(null);
</script>

<Card data-testid="backup-target" data-state={target.state}>
  <div class="mb-3 flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
    <div class="min-w-0">
      <h2 class="text-title font-semibold text-fg-1">{target.display_name}</h2>
      <p class="truncate text-meta text-fg-3" title={target.repository}>
        {target.place_label}
      </p>
    </div>
    <div class="flex flex-wrap items-center gap-2">
      <Button
        variant={target.primary_act === 'run' ? 'primary' : 'secondary'}
        icon="archived"
        class="touch:min-h-11"
        loading={busy === 'run'}
        disabled={closed || busy !== null}
        disabledReason={closed ? maintenance.state.message : otherBusy}
        data-testid="target-run"
        onclick={() => onrun(target.target_id)}
      >
        Back up now
      </Button>
      <Button
        variant={target.primary_act === 'check' ? 'primary' : 'secondary'}
        icon="circle-check"
        class="touch:min-h-11"
        title="Restores the newest backup on a scratch server and counts what came back."
        loading={busy === 'check'}
        disabled={closed || !!unavailable || (busy !== null && busy !== 'check')}
        disabledReason={copyReason}
        data-testid="target-check"
        onclick={() => oncheck(target.target_id)}
      >
        Check now
      </Button>
      <Button
        icon="look-up"
        class="touch:min-h-11"
        title="Each check reads the next share of the backup data to find damage, so all of it is read over several checks. Restores nothing."
        loading={busy === 'read'}
        disabled={closed || !!unavailable || (busy !== null && busy !== 'read')}
        disabledReason={copyReason}
        data-testid="target-read"
        onclick={() => onread(target.target_id)}
      >
        Check data now
      </Button>
    </div>
  </div>

  <p
    class="mb-2 flex flex-wrap items-start gap-x-2 gap-y-2 rounded-control border px-3 py-2 text-body text-fg-1 {look.box}"
    data-testid="target-state"
    data-tone={target.tone}
  >
    <Icon name={look.icon} size={16} class="mt-0.5 {look.iconClass}" />
    <span class="min-w-0 flex-1 basis-60">{target.state_message}</span>
    {#if target.see_runs_label}
      <Button
        size={target.primary_act === 'runs' ? 'md' : 'sm'}
        variant={target.primary_act === 'runs' ? 'primary' : 'secondary'}
        icon="recent"
        class="touch:min-h-11"
        data-testid="target-see-runs"
        onclick={openRuns}
      >
        {target.see_runs_label}
      </Button>
    {/if}
  </p>
  {#if target.warnings.length > 0}
    <ul
      class="mb-2 flex flex-col gap-1 rounded-control border border-warn-line bg-warn-soft px-3 py-2 text-body text-fg-1"
      data-testid="target-warnings"
    >
      {#each target.warnings as sentence (sentence)}
        <li class="flex items-start gap-2">
          <Icon name="triangle-alert" size={16} class="mt-0.5 text-warn-text" />
          <span>{sentence}</span>
        </li>
      {/each}
    </ul>
  {/if}
  {#if !target.enabled}
    <p class="mb-3"><Badge tone="warn">Scheduled backups are off</Badge></p>
  {/if}
  {#if target.bucket_versioning_message}
    <p class="mb-3 text-meta text-fg-2" data-testid="target-bucket">
      {target.bucket_versioning_message}
    </p>
  {/if}

  <dl class="mt-3 mb-4 grid gap-x-8 gap-y-3 text-body sm:grid-cols-2 lg:grid-cols-4">
    <div>
      <dt
        class="text-meta text-fg-3"
        title="When the newest copy that was restored in a test and came out right was made"
      >
        Last good backup
      </dt>
      <dd class="text-fg-1" data-testid="target-last-good">
        {target.last_verified_at
          ? formatInstant(target.last_verified_at)
          : 'Not tested yet'}
      </dd>
    </div>
    <div>
      <dt class="text-meta text-fg-3">Last backup</dt>
      <dd class="text-fg-1" data-testid="target-last-run">
        {target.last_success_at ? formatInstant(target.last_success_at) : 'No backup yet'}
      </dd>
    </div>
    <div>
      <dt class="text-meta text-fg-3">Next backup</dt>
      <dd class="text-fg-1" data-testid="target-next">
        {target.next_due_at ? formatInstant(target.next_due_at) : 'Not scheduled'}
      </dd>
    </div>
    <div>
      <dt class="text-meta text-fg-3">Size of the last backup</dt>
      <dd class="text-fg-1 tabular-nums">{formatBytes(target.bytes_total)}</dd>
    </div>
    <div>
      <dt class="text-meta text-fg-3">Schedule</dt>
      <dd class="text-fg-1">{schedule}</dd>
    </div>
    <div>
      <dt class="text-meta text-fg-3">Copies kept</dt>
      <dd class="text-fg-1">{keeps}</dd>
    </div>
    <div class="sm:col-span-2">
      <dt class="text-meta text-fg-3">What is copied</dt>
      <dd class="text-fg-1" data-testid="target-includes">
        {copied.length > 0 ? copied.join(', ') : 'The library database only'}
        {#if target.includes.sources.length > 0}
          <span class="block text-meta text-fg-2">
            Folders you named: {target.includes.sources.join(', ')}
          </span>
        {/if}
      </dd>
    </div>
  </dl>

  {#if target.not_included.length > 0}
    <div class="mb-4" data-testid="target-not-included">
      <p class="text-meta text-fg-3">Not copied</p>
      <ul class="list-disc pl-5 text-body text-fg-2">
        {#each target.not_included as sentence (sentence)}
          <li>{sentence}</li>
        {/each}
      </ul>
    </div>
  {/if}

  <h3 class="mb-2 text-body font-semibold text-fg-1">Restore points</h3>
  <div class="mb-4">
    {#key version}<RestorePoints
        targetId={target.target_id}
        unavailable={target.copies_unavailable}
      />{/key}
  </div>

  <Disclosure
    bind:open={settingsOpen}
    class="mb-2"
    summaryClass="py-2 touch:min-h-11 text-body font-semibold text-fg-1"
    data-testid="target-settings-disclosure"
  >
    {#snippet summary()}Schedule and what is copied{/snippet}
    <div class="pt-2">
      <TargetSettings
        {target}
        {timeZones}
        onsave={(patch) => onsave(target.target_id, patch)}
      />
    </div>
  </Disclosure>

  <div bind:this={runsBox}>
    <Disclosure
      bind:open={runsOpen}
      summaryClass="py-2 touch:min-h-11 text-body font-semibold text-fg-1"
      data-testid="target-runs-disclosure"
    >
      {#snippet summary()}Recent backups{/snippet}
      <div class="pt-2">
        {#if runsOpen}<TargetRuns targetId={target.target_id} />{/if}
      </div>
    </Disclosure>
  </div>
</Card>
