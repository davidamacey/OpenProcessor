<script lang="ts">
  /**
   * The calendars of one account, each with a switch and, when it is on, the two things it can do
   * without asking and the trust offer. A change applies at once and the message offers Undo; the server's answer is the list afterwards. `onchanged` tells the page to read
   * the account again (its count of calendars that are on).
   */
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import SourceSwitches from './SourceSwitches.svelte';
  import TrustOffer from './TrustOffer.svelte';
  import type {
    CalendarAccount,
    CalendarSource,
    CalendarSourceToggle,
  } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getSources, patchSources, type SourceSwitch } from '$lib/api_libraryCalendar';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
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
  let accepting = $state<string | null>(null);

  type Limits = Pick<
    CalendarSourceToggle,
    'auto_album_min_photos' | 'auto_accept_min_score'
  >;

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

  const toggleOf = (
    s: CalendarSource,
    over: Partial<CalendarSourceToggle>,
  ): SourceSwitch => ({
    source_id: s.source_id,
    enabled: s.enabled,
    auto_album_min_photos: s.auto_album_min_photos,
    auto_accept_min_score: s.auto_accept_min_score,
    ...over,
  });

  /** Writes one change to one calendar; the message says what happened and Undo writes back
   *  what it replaced. False when the server refused (its sentence is shown). */
  async function write(
    source: CalendarSource,
    change: Partial<CalendarSourceToggle>,
    said: string,
    undo = true,
  ): Promise<boolean> {
    if (busy) return false;
    busy = true;
    // A dismissed offer is not on the source: undoing "Not now" forgets the answer.
    const before = toggleOf(
      source,
      'trust_offer_dismissed' in change ? { trust_offer_dismissed: null } : {},
    );
    try {
      sources = (
        await patchSources(account.account_id, { sources: [toggleOf(source, change)] })
      ).sources;
      toastStore.push({
        kind: 'success',
        text: said,
        ttl_ms: 8000,
        action: undo
          ? {
              label: 'Undo',
              run: () => {
                const now = sources.find((s) => s.source_id === source.source_id);
                if (now) void write(now, before, `Undone: ${source.title}`, false);
              },
            }
          : undefined,
      });
      onchanged();
      return true;
    } catch (e) {
      toastStore.error(apiErrorText(e));
      await load();
      return false;
    } finally {
      busy = false;
    }
  }

  const setEnabled = (source: CalendarSource, enabled: boolean): Promise<boolean> =>
    write(source, { enabled }, `${source.title} is ${enabled ? 'on' : 'off'}`);

  const notNow = (source: CalendarSource): Promise<boolean> =>
    write(
      source,
      { trust_offer_dismissed: source.trust?.offer ?? null },
      `${source.title}: this offer will not be made again`,
    );

  function setLimit(source: CalendarSource, change: Partial<Limits>): Promise<boolean> {
    const [field, value] = Object.entries(change)[0] as [keyof Limits, number | null];
    const what =
      field === 'auto_album_min_photos'
        ? value === null
          ? 'Albums are no longer saved automatically'
          : `Albums are saved automatically from ${plural(value, 'photo')}`
        : value === null
          ? 'Matches are no longer accepted automatically'
          : `Matches scoring ${value} or more are accepted automatically`;
    return write(source, change, `${source.title}: ${what}`);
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
            class="flex min-h-8 items-center gap-2 text-body text-fg-1 touch:min-h-11"
          >
            <input
              type="checkbox"
              checked={s.enabled}
              disabled={busy}
              onchange={(e) => void setEnabled(s, e.currentTarget.checked)}
            />
            <span class="min-w-0 truncate" title={s.title}>{s.title}</span>
            <span class="text-meta text-fg-3">{s.time_zone}</span>
            {#if s.last_synced_at}
              <span class="text-meta text-fg-3">
                Read {formatInstant(s.last_synced_at)}
              </span>
            {/if}
          </label>
          {#if s.enabled}
            <div class="ml-6 mt-1 flex flex-col gap-2">
              {#if s.trust}
                <TrustOffer
                  trust={s.trust}
                  {busy}
                  onturnoff={() => void setEnabled(s, false)}
                  onaccept={() => (accepting = s.source_id)}
                  onlater={() => void notNow(s)}
                />
              {/if}
              <SourceSwitches
                source={s}
                {busy}
                wantScore={accepting === s.source_id}
                onsave={(change) => setLimit(s, change)}
              />
            </div>
          {/if}
        </li>
      {/each}
    </ul>
  {/if}
</div>
