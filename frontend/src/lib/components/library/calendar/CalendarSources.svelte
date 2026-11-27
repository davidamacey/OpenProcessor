<script lang="ts">
  /**
   * The calendars of one account, each with a switch. A switch applies at once and the message
   * offers Undo; the server's answer is the list afterwards. `onchanged` tells the page to read
   * the account again (its count of calendars that are on).
   */
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { CalendarAccount, CalendarSource } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getSources, patchSources } from '$lib/api_libraryCalendar';
  import { formatInstant } from '$lib/format/date';
  import { toastStore } from '$stores/toast.svelte';

  interface Props {
    account: CalendarAccount;
    onchanged: () => void;
  }
  let { account, onchanged }: Props = $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state('');
  let sources = $state.raw<CalendarSource[]>([]);
  let busy = $state(false);

  async function load(signal?: AbortSignal): Promise<void> {
    status = 'loading';
    try {
      sources = (await getSources(account.account_id, signal)).sources;
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      error = apiErrorText(e);
      status = 'failed';
    }
  }

  $effect(() => {
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  async function set(
    source: CalendarSource,
    enabled: boolean,
    undo = true,
  ): Promise<void> {
    if (busy) return;
    busy = true;
    try {
      sources = (
        await patchSources(account.account_id, {
          sources: [{ source_id: source.source_id, enabled }],
        })
      ).sources;
      toastStore.push({
        kind: 'success',
        text: `${source.title} is ${enabled ? 'on' : 'off'}`,
        ttl_ms: 8000,
        ...(undo
          ? { action: { label: 'Undo', run: () => void set(source, !enabled, false) } }
          : {}),
      });
      onchanged();
    } catch (e) {
      toastStore.error(apiErrorText(e));
      await load();
    } finally {
      busy = false;
    }
  }
</script>

<div class="mt-3 border-t border-line pt-3" data-testid="account-sources">
  {#if status === 'loading'}
    <Skeleton lines={2} />
  {:else if status === 'failed'}
    <p class="flex flex-wrap items-center gap-2 text-body text-danger-text" role="alert">
      {error}
      <Button size="sm" onclick={() => void load()}>Retry</Button>
    </p>
  {:else if sources.length === 0}
    <p class="text-body text-fg-2">This account has no calendars to switch on.</p>
  {:else}
    <p class="mb-2 text-meta text-fg-2">
      Only the calendars that are on are read for events and memories.
    </p>
    <ul class="flex flex-col gap-1">
      {#each sources as s (s.source_id)}
        <li data-testid="source-row">
          <label
            class="flex min-h-8 items-center gap-2 text-body text-fg-1 max-md:min-h-11"
          >
            <input
              type="checkbox"
              checked={s.enabled}
              disabled={busy}
              onchange={(e) => void set(s, e.currentTarget.checked)}
            />
            <span class="min-w-0 truncate" title={s.title}>{s.title}</span>
            <span class="text-meta text-fg-3">{s.time_zone}</span>
            {#if s.last_synced_at}
              <span class="text-meta text-fg-3">
                Read {formatInstant(s.last_synced_at)}
              </span>
            {/if}
          </label>
        </li>
      {/each}
    </ul>
  {/if}
</div>
