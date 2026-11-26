<script lang="ts">
  /**
   * The services behind the app and whether each answers. The API and the VLM come from the
   * global health the shell polls (a healthy API shows nothing in the top bar, so this is where
   * the whole picture lives); the rest are the rows `GET {API_PREFIX}/system/status` serves from
   * the readiness probes: database, task queue, inference server, library store, models, faces
   * and disk space. A service the API does not report has no row.
   */
  import { untrack } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Card from '$components/ui/Card.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { getSystemStatus } from '$lib/api_stats';
  import { formatTime } from '$lib/format/time';
  import type { SystemServiceRow } from '$lib/types_health';
  import { healthStore } from '$stores/health.svelte';

  interface Row {
    id: string;
    name: string;
    up: boolean;
    /** What the API said about it. */
    detail: string | null;
    /** The state is a connection (online or not) rather than a check (fine or a problem). */
    connection: boolean;
  }

  const health = $derived(healthStore.health);
  const reachable = $derived(
    healthStore.error === null && healthStore.lastChecked !== null,
  );

  let services = $state.raw<SystemServiceRow[] | null>(null);
  let servicesError = $state<string | null>(null);

  async function loadServices(signal?: AbortSignal): Promise<void> {
    try {
      services = (await getSystemStatus(signal)).services;
      servicesError = null;
    } catch (e) {
      if (signal?.aborted) return;
      servicesError = apiErrorText(e);
    }
  }

  // Read when the API can be reached (and again each time it comes back).
  $effect(() => {
    if (!reachable) return;
    const ctrl = new AbortController();
    untrack(() => void loadServices(ctrl.signal));
    return () => ctrl.abort();
  });

  const rows = $derived.by((): Row[] => {
    if (!health || !reachable) return [];
    const out: Row[] = [
      {
        id: 'api',
        name: 'API',
        up: healthStore.ok,
        detail: healthStore.ok
          ? health.version
            ? `Version ${health.version}`
            : null
          : 'The API answers that it is down.',
        connection: true,
      },
      ...(services ?? []).map((s): Row => ({
        id: s.key,
        name: s.label,
        up: s.ok,
        detail: s.detail,
        connection: false,
      })),
    ];
    if (health.vlm) {
      const vlm = health.vlm;
      out.push({
        id: 'vlm',
        name: 'Labelling model (VLM)',
        up: vlm.reachable,
        detail:
          [vlm.model, vlm.last_error ?? vlm.detail].filter(Boolean).join(': ') || null,
        connection: true,
      });
    }
    return out;
  });
  let checking = $state(false);

  async function checkAgain(): Promise<void> {
    checking = true;
    try {
      await Promise.all([healthStore.poll(), loadServices()]);
    } finally {
      checking = false;
    }
  }
</script>

<div data-testid="system-status">
  {#if healthStore.lastChecked === null}
    <Skeleton block class="h-32 w-full" />
  {:else if !reachable}
    <Card data-testid="system-status-unreachable">
      <div class="flex items-center justify-between gap-3">
        <div class="min-w-0">
          <h2 class="text-body font-medium text-fg-1">API</h2>
          <p class="text-meta text-fg-2">
            Cannot reach the API at {window.location.host}: {healthStore.error ??
              'no response'}
          </p>
          <p class="text-meta text-fg-3">
            The other services cannot be checked until the API answers.
          </p>
        </div>
        <Chip tone="danger" icon="triangle-alert">Unreachable</Chip>
      </div>
    </Card>
  {:else}
    <Card padded={false}>
      <ul class="divide-y divide-line">
        {#each rows as row (row.id)}
          <li
            class="flex items-center justify-between gap-3 px-4 py-3"
            data-service={row.id}
          >
            <div class="min-w-0">
              <h2 class="text-body font-medium text-fg-1">{row.name}</h2>
              {#if row.detail}<p class="text-meta text-fg-2">{row.detail}</p>{/if}
            </div>
            {#if row.up}
              <Chip tone="success" icon="check">{row.connection ? 'Online' : 'OK'}</Chip>
            {:else}
              <Chip tone="danger" icon="triangle-alert"
                >{row.connection ? 'Not reachable' : 'Problem'}</Chip
              >
            {/if}
          </li>
        {/each}
      </ul>
    </Card>
    {#if servicesError}
      <div class="mt-3" data-testid="system-services-failed">
        <ErrorState
          title="The other services did not load"
          message={servicesError}
          onretry={() => void loadServices()}
        />
      </div>
    {/if}
  {/if}
  <div class="mt-3 flex items-center gap-3">
    <Button icon="refresh-cw" loading={checking} onclick={() => void checkAgain()}
      >Check again</Button
    >
    <span class="text-meta text-fg-3" data-testid="system-status-checked"
      >Last checked {formatTime(healthStore.lastChecked)}</span
    >
  </div>
</div>
