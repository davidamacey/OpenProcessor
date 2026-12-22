<script lang="ts">
  /**
   * The notice above the calendars when a connection stopped working (the provider no longer
   * accepts it). It names the account, says the stored reason in words and offers the one way forward.
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { CalendarAccount } from '$contracts/ts/libraryWire';
  import { RECONNECT_REASONS, wordsOf } from './calendarLabels';

  interface Props {
    account: CalendarAccount;
    onreconnect: (account: CalendarAccount) => void;
  }
  let { account, onreconnect }: Props = $props();
</script>

<section
  class="mb-4 flex flex-wrap items-center gap-3 rounded-card border border-warn-line bg-warn-soft px-4 py-3"
  aria-label="Calendar needs attention"
  data-testid="reconnect-banner"
>
  <Icon name="triangle-alert" size={20} class="text-warn-text" />
  <div class="min-w-0 flex-1">
    <p class="text-body font-medium text-fg-1">
      <span class="break-all">{account.display_name}</span> needs to be reconnected
    </p>
    {#if account.last_error}
      <p class="text-meta text-fg-2">{wordsOf(RECONNECT_REASONS, account.last_error)}</p>
    {/if}
  </div>
  <Button
    variant="primary"
    class="touch:min-h-11"
    icon="link"
    onclick={() => onreconnect(account)}
  >
    Reconnect
  </Button>
</section>
