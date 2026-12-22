<script lang="ts">
  /**
   * Calendars: connect Google Calendar or a CalDAV calendar or add a calendar file or link, see what is connected and whether
   * it works, switch an account's calendars on and off, make albums from calendar entries, review
   * the matches between calendar entries and events, and disconnect. What is shown, in what state and with which count is the server's.
   */
  import AccountList from '$components/library/calendar/AccountList.svelte';
  import AlbumSuggestions from '$components/library/calendar/AlbumSuggestions.svelte';
  import AddIcsDialog from '$components/library/calendar/AddIcsDialog.svelte';
  import BirthdayLinks from '$components/library/calendar/BirthdayLinks.svelte';
  import CalendarMatches from '$components/library/calendar/CalendarMatches.svelte';
  import ConnectCaldavDialog from '$components/library/calendar/ConnectCaldavDialog.svelte';
  import ConnectGoogleDialog from '$components/library/calendar/ConnectGoogleDialog.svelte';
  import DisconnectDialog from '$components/library/calendar/DisconnectDialog.svelte';
  import ReconnectBanner from '$components/library/calendar/ReconnectBanner.svelte';
  import Button from '$components/ui/Button.svelte';
  import EmptyState from '$components/ui/EmptyState.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import PageShell from '$components/ui/PageShell.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { CalendarAccount } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getCalendarAccounts, syncAccount } from '$lib/api_libraryCalendar';
  import { followJob } from '$lib/jobs/followJob';
  import { toastStore } from '$stores/toast.svelte';

  type Dialog =
    | { kind: 'google'; account?: CalendarAccount }
    | { kind: 'caldav'; account?: CalendarAccount }
    | { kind: 'ics' }
    | { kind: 'disconnect'; account: CalendarAccount };

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<unknown>(null);
  let accounts = $state.raw<CalendarAccount[]>([]);
  let googleConfigured = $state(true);
  let decidedBy = $state.raw<Record<string, string>>({});
  let dialog = $state<Dialog | null>(null);
  let syncing = $state<string | null>(null);

  const empty = $derived(status === 'ready' && accounts.length === 0);
  const needsReconnect = $derived(accounts.filter((a) => a.status === 'needs_reauth'));
  // One primary act: the banner's or the empty state's, else the header's. It is the act that
  // works: Connect Google, or Add a calendar file or link while Google sign-in is not set up.
  const headerPrimary = $derived(needsReconnect.length === 0);

  async function load(signal?: AbortSignal, quiet = false): Promise<void> {
    if (!quiet) status = 'loading';
    try {
      const got = await getCalendarAccounts(signal);
      accounts = got.accounts;
      googleConfigured = got.google_client_configured;
      decidedBy = got.labels.decided_by;
      status = 'ready';
    } catch (e) {
      if (signal?.aborted) return;
      error = e;
      status = 'failed';
    }
  }

  $effect(() => {
    const ctrl = new AbortController();
    void load(ctrl.signal);
    return () => ctrl.abort();
  });

  /** The sign-in the account's own kind of calendar uses. */
  function reconnect(account: CalendarAccount): void {
    dialog =
      account.provider === 'caldav'
        ? { kind: 'caldav', account }
        : { kind: 'google', account };
  }

  async function sync(account: CalendarAccount): Promise<void> {
    syncing = account.account_id;
    try {
      const ref = await syncAccount(account.account_id);
      toastStore.info(`Reading ${account.display_name}`);
      const done = await followJob(ref.id);
      if (done.status === 'completed' || done.status === 'completed_with_errors') {
        toastStore.success(`${account.display_name} is up to date`);
      } else {
        toastStore.error(
          done.error_message ?? `${account.display_name} could not be read`,
        );
      }
    } catch (e) {
      toastStore.error(apiErrorText(e));
    } finally {
      syncing = null;
      void load(undefined, true);
    }
  }

  function closed(): void {
    dialog = null;
    void load(undefined, true);
  }
</script>

{#snippet connectActs(primary: boolean)}
  <Button
    variant={primary && googleConfigured ? 'primary' : 'secondary'}
    class="touch:min-h-11"
    icon="calendar"
    disabled={!googleConfigured}
    title={googleConfigured ? undefined : 'Google sign-in is not set up on this server'}
    data-testid="connect-google"
    onclick={() => (dialog = { kind: 'google' })}
  >
    Connect Google Calendar
  </Button>
  <Button
    variant="secondary"
    class="touch:min-h-11"
    icon="calendar"
    data-testid="connect-caldav"
    onclick={() => (dialog = { kind: 'caldav' })}
  >
    Connect CalDAV calendar
  </Button>
  <Button
    variant={primary && !googleConfigured ? 'primary' : 'secondary'}
    class="touch:min-h-11"
    icon="plus"
    data-testid="add-ics"
    onclick={() => (dialog = { kind: 'ics' })}
  >
    Add a calendar file or link
  </Button>
{/snippet}

<PageShell data-testid="calendars-page">
  <PageHeader
    title="Calendars"
    description="Connect your calendars so events, trips and memories can take the names you gave them."
  >
    {#snippet actions()}
      {#if !empty && status === 'ready'}
        {@render connectActs(headerPrimary)}
      {:else if status === 'loading'}
        <Skeleton block class="h-9 w-48" />
        <Skeleton block class="h-9 w-44" />
      {/if}
    {/snippet}
  </PageHeader>

  {#if status === 'ready' && !googleConfigured}
    <p
      class="mb-4 flex items-start gap-2 rounded-card border border-info-line bg-info-soft px-3 py-2 text-body text-info-text"
      data-testid="google-not-configured"
    >
      <Icon name="info" size={16} class="mt-0.5" />
      <span>
        Google sign-in is not set up on this server. Ask whoever runs it to set it up.
        Calendar files and links, and CalDAV calendars, work without it.
      </span>
    </p>
  {/if}

  {#if status === 'loading'}
    <div data-testid="calendars-loading">
      <div
        class="flex items-center gap-4 rounded-card border border-line bg-surface-1 p-4"
        data-testid="calendars-loading-account"
      >
        <Skeleton block class="size-5 shrink-0" />
        <Skeleton lines={2} class="min-w-0 flex-1" />
        <Skeleton block class="h-8 w-28 shrink-0" />
      </div>
      <div class="mt-8 flex flex-col gap-3" data-testid="calendars-loading-sections">
        <Skeleton lines={1} class="w-48" />
        {#each [0, 1, 2] as n (n)}
          <Skeleton block class="h-16" />
        {/each}
      </div>
    </div>
  {:else if status === 'failed'}
    <ErrorState title="Your calendars did not load" {error} onretry={() => void load()} />
  {:else if empty}
    <EmptyState
      icon="calendar"
      title="No calendars connected"
      description="Connect a calendar and events that match your photos get their real names."
    >
      {#snippet action()}
        <div class="flex flex-wrap justify-center gap-2">
          {@render connectActs(true)}
        </div>
      {/snippet}
    </EmptyState>
  {:else}
    {#each needsReconnect as a (a.account_id)}
      <ReconnectBanner account={a} onreconnect={reconnect} />
    {/each}
    <AccountList
      {accounts}
      {syncing}
      onsync={(a) => void sync(a)}
      onreconnect={reconnect}
      ondisconnect={(a) => (dialog = { kind: 'disconnect', account: a })}
      onchanged={() => void load(undefined, true)}
    />
    <div class="mt-8"><AlbumSuggestions /></div>
    <div class="mt-2"><CalendarMatches {decidedBy} /></div>
    <div class="mt-2"><BirthdayLinks /></div>
  {/if}
</PageShell>

{#if dialog?.kind === 'google'}
  <ConnectGoogleDialog
    account={dialog.account}
    onclose={() => (dialog = null)}
    onconnected={closed}
  />
{:else if dialog?.kind === 'caldav'}
  <ConnectCaldavDialog
    account={dialog.account}
    onclose={() => (dialog = null)}
    onconnected={closed}
  />
{:else if dialog?.kind === 'ics'}
  <AddIcsDialog onclose={() => (dialog = null)} onadded={closed} />
{:else if dialog?.kind === 'disconnect'}
  <DisconnectDialog
    account={dialog.account}
    onclose={() => (dialog = null)}
    ondone={closed}
  />
{/if}
