<script lang="ts">
  /**
   * The Backup page: whether the library is safe. A card per target with its served state,
   * the last good backup and the restore points; Back up now and Check now follow their job;
   * the library kept from before a restore can be undone or freed; and with no target the page
   * says how to add one on the server. The words come from the server; the page lays them out.
   */
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Card from '$components/ui/Card.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type {
    BackupOverview,
    BackupTargetPatch,
    JobRefWire,
  } from '$contracts/ts/libraryWire';
  import {
    discardPreviousDatabase,
    getBackupOverview,
    patchBackupTarget,
    startBackupRun,
    startBackupVerify,
    undoRestore,
  } from '$lib/api_backup';
  import { ApiError, apiErrorText, structuredDetail } from '$lib/api_errors';
  import { getDeploymentJob } from '$lib/api_jobs';
  import { followJob } from '$lib/jobs/followJob';
  import { JOB_DONE_STATUSES } from '$lib/types_jobs';
  import { maintenance } from '$stores/maintenance.svelte';
  import { toastStore } from '$stores/toast.svelte';
  import KeptDatabaseBanner from './KeptDatabaseBanner.svelte';
  import TargetCard from './TargetCard.svelte';

  let overview = $state<BackupOverview | null>(null);
  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let busy = $state<Record<string, 'run' | 'check' | 'read' | null>>({});
  let version = $state(0);
  const ctrl = new AbortController();

  const CHECK_SERVER = 'Check that the server is running, then try again.';
  // The server's own sentence when it sent one; a reply with no reason says so instead of a bare status.
  const failureText = $derived.by(() => {
    const served =
      error instanceof ApiError && !error.detail && !structuredDetail(error)
        ? 'The server answered with an error but gave no reason.'
        : apiErrorText(error);
    return `${served} ${CHECK_SERVER}`;
  });

  async function load(quiet = false): Promise<void> {
    if (!quiet) status = 'loading';
    try {
      const next = await getBackupOverview(ctrl.signal);
      maintenance.accept(next.maintenance);
      overview = next;
      status = 'ready';
    } catch (e) {
      if (ctrl.signal.aborted) return;
      if (quiet) toastStore.error(apiErrorText(e));
      else {
        error = e;
        status = 'failed';
      }
    }
  }

  /** Follows a started job to its end and says how it ended in the server's words. */
  async function finish(started: JobRefWire): Promise<void> {
    const done = await followJob(started.id, {
      read: getDeploymentJob,
      signal: ctrl.signal,
    });
    if (JOB_DONE_STATUSES.includes(done.status)) {
      toastStore.success(`${started.label} finished`);
    } else {
      toastStore.error(done.error_message ?? `${started.label} did not finish`);
    }
    version += 1;
    await load(true);
  }

  async function act(
    targetId: string,
    kind: 'run' | 'check' | 'read',
    start: () => Promise<JobRefWire>,
  ): Promise<void> {
    if (busy[targetId]) return;
    busy[targetId] = kind;
    try {
      const started = await start();
      toastStore.success(`${started.label} started`);
      await finish(started);
    } catch (e) {
      if (!ctrl.signal.aborted) toastStore.error(apiErrorText(e));
    } finally {
      busy[targetId] = null;
    }
  }

  async function save(
    targetId: string,
    patch: Partial<BackupTargetPatch>,
  ): Promise<void> {
    const updated = await patchBackupTarget(targetId, patch);
    if (overview) {
      overview = {
        ...overview,
        targets: overview.targets.map((t) => (t.target_id === targetId ? updated : t)),
      };
    }
    toastStore.success(`Settings of ${updated.display_name} saved`);
  }

  async function copyCommand(command: string): Promise<void> {
    try {
      await navigator.clipboard.writeText(command);
      toastStore.success('Command copied');
    } catch {
      toastStore.error('The command could not be copied. Select it and copy it by hand.');
    }
  }

  async function undo(): Promise<void> {
    const started = await undoRestore();
    maintenance.expectRestore(started.id);
  }

  async function free(): Promise<void> {
    const started = await discardPreviousDatabase();
    void finish(started).catch((e: unknown) => {
      if (!ctrl.signal.aborted) toastStore.error(apiErrorText(e));
    });
  }

  onMount(() => {
    void load();
    return () => ctrl.abort();
  });
</script>

<PageShell width="full" data-testid="backup-page">
  <PageHeader
    title="Backup"
    description="Copies of your library, and how to get one back."
  />

  {#if status === 'loading'}
    <div data-testid="backup-loading" role="status" aria-label="Loading" aria-busy="true">
      <Card data-testid="backup-target-skeleton" aria-hidden="true">
        <div class="mb-4 flex items-start justify-between gap-4">
          <div class="w-1/3"><Skeleton lines={2} /></div>
          <div class="flex gap-2">
            <div class="w-28"><Skeleton block class="h-9" /></div>
            <div class="w-28"><Skeleton block class="h-9" /></div>
          </div>
        </div>
        <Skeleton lines={1} class="mb-4" />
        <div class="mb-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {#each [0, 1, 2, 3] as cell (cell)}<Skeleton lines={2} />{/each}
        </div>
        <div class="flex flex-col gap-2">
          {#each [0, 1, 2] as row (row)}
            <div data-testid="skeleton-restore-row"><Skeleton block class="h-14" /></div>
          {/each}
        </div>
      </Card>
    </div>
  {:else if status === 'failed'}
    <ErrorState
      title="The backup page did not load"
      message={failureText}
      onretry={() => void load()}
    />
  {:else if overview}
    {#if overview.kept_database}
      <KeptDatabaseBanner kept={overview.kept_database} onundo={undo} ondiscard={free} />
    {/if}
    {#if overview.targets.length === 0}
      {@const command = overview.add_target_command}
      <EmptyState
        icon="archived"
        title="There is no place to back up to yet"
        description={overview.add_target_hint}
      >
        {#snippet action()}
          <div
            class="flex max-w-full items-center gap-2 rounded-control border border-line bg-surface-2 py-1 pr-1 pl-3"
          >
            <code
              class="min-w-0 break-all text-body text-fg-1"
              data-testid="add-target-command"
            >
              {command}
            </code>
            <Button
              size="sm"
              icon="copy"
              aria-label="Copy the command"
              data-testid="add-target-copy"
              onclick={() => void copyCommand(command)}
            />
          </div>
        {/snippet}
      </EmptyState>
    {:else}
      <div class="flex flex-col gap-6">
        {#each overview.targets as target (target.target_id)}
          <TargetCard
            {target}
            timeZones={overview.time_zones}
            busy={busy[target.target_id] ?? null}
            {version}
            onrun={(id) => void act(id, 'run', () => startBackupRun(id))}
            oncheck={(id) => void act(id, 'check', () => startBackupVerify(id, null))}
            onread={(id) =>
              void act(id, 'read', () => startBackupVerify(id, null, 'check'))}
            onsave={save}
          />
        {/each}
      </div>
    {/if}
  {/if}
</PageShell>
