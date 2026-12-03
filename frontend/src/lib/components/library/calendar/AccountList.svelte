<script lang="ts">
  /**
   * The connected calendars, one row each: what kind it is, whether it works, when it was last
   * read and how many of its calendars are on. A row syncs, reconnects, shows its calendars and
   * disconnects; each act is the page's, this list only asks for it.
   */
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import Card from '$components/ui/Card.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { CalendarAccount } from '$contracts/ts/libraryWire';
  import { formatInstant } from '$lib/format/date';
  import { plural } from '$lib/format/plural';
  import CalendarSources from './CalendarSources.svelte';
  import {
    PROVIDER_ICONS,
    PROVIDER_LABELS,
    STATUS_LABELS,
    STATUS_TONES,
    wordsOf,
  } from './calendarLabels';

  interface Props {
    accounts: readonly CalendarAccount[];
    /** The account being synced now. */
    syncing: string | null;
    onsync: (account: CalendarAccount) => void;
    onreconnect: (account: CalendarAccount) => void;
    ondisconnect: (account: CalendarAccount) => void;
    onchanged: () => void;
  }
  let { accounts, syncing, onsync, onreconnect, ondisconnect, onchanged }: Props =
    $props();

  let open = $state<readonly string[]>([]);
  const toggle = (id: string): void => {
    open = open.includes(id) ? open.filter((o) => o !== id) : [...open, id];
  };
</script>

<ul class="flex flex-col gap-3" data-testid="account-list">
  {#each accounts as a (a.account_id)}
    {@const active = a.status === 'active'}
    <li data-testid="account-row" data-status={a.status}>
      <Card>
        <div class="flex flex-wrap items-center gap-x-4 gap-y-2">
          <Icon
            name={PROVIDER_ICONS[a.provider] ?? 'calendar'}
            size={20}
            class="text-fg-2"
          />
          <div class="min-w-0 grow basis-56">
            <p class="truncate text-body font-medium text-fg-1" title={a.display_name}>
              {a.display_name}
            </p>
            <p class="flex flex-wrap items-center gap-x-3 text-meta text-fg-2">
              <span>{wordsOf(PROVIDER_LABELS, a.provider)}</span>
              <span class="tabular-nums">{plural(a.sources_enabled, 'calendar')} on</span>
              <span>
                {a.last_sync_at
                  ? `Last read ${formatInstant(a.last_sync_at)}`
                  : 'Not read yet'}
              </span>
            </p>
          </div>
          <Badge tone={STATUS_TONES[a.status] ?? 'neutral'}>
            {wordsOf(STATUS_LABELS, a.status)}
          </Badge>
          <div class="flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              class="touch:min-h-11"
              icon="refresh-cw"
              loading={syncing === a.account_id}
              disabled={!active}
              title={active
                ? 'Read this account for new events now'
                : 'Reconnect this account before it can be read'}
              data-testid="account-sync"
              onclick={() => onsync(a)}
            >
              Sync now
            </Button>
            <Button
              size="sm"
              class="touch:min-h-11"
              icon={open.includes(a.account_id) ? 'chevron-up' : 'chevron-down'}
              aria-expanded={open.includes(a.account_id)}
              data-testid="account-sources-toggle"
              onclick={() => toggle(a.account_id)}
            >
              Calendars
            </Button>
            {#if a.status === 'needs_reauth'}
              <Button
                size="sm"
                class="touch:min-h-11"
                icon="link"
                data-testid="account-reconnect"
                onclick={() => onreconnect(a)}
              >
                Reconnect
              </Button>
            {/if}
            <Button
              size="sm"
              variant="ghost"
              class="touch:min-h-11"
              icon="unlink"
              data-testid="account-disconnect"
              onclick={() => ondisconnect(a)}
            >
              Disconnect
            </Button>
          </div>
        </div>
        {#if open.includes(a.account_id)}
          <CalendarSources account={a} {onchanged} />
        {/if}
      </Card>
    </li>
  {/each}
</ul>
