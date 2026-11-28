<script lang="ts">
  /**
   * What the server noticed about one calendar: a banner with its sentence and the one act it
   * offers, "Turn this calendar off" or "Accept its matches for me", and "Not now", which the page
   * stores so the offer is not made again. The sentence, and whether there is an offer at all, are
   * the server's. Taking it is the person's click.
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { SourceTrust } from '$contracts/ts/libraryWire';

  interface Props {
    trust: SourceTrust;
    busy: boolean;
    onturnoff: () => void;
    onaccept: () => void;
    onlater: () => void;
  }
  let { trust, busy, onturnoff, onaccept, onlater }: Props = $props();
</script>

{#if trust.offer && trust.sentence}
  <div
    class="flex flex-wrap items-center justify-between gap-2 rounded-card border border-line bg-surface-2 px-3 py-2"
    data-testid="trust-offer"
  >
    <p class="flex min-w-0 items-start gap-2 text-body text-fg-1">
      <Icon name="info" size={16} class="mt-0.5 shrink-0 text-fg-2" />
      <span>{trust.sentence}</span>
    </p>
    <div class="flex flex-wrap items-center gap-2">
      {#if trust.offer === 'disable'}
        <Button
          size="sm"
          class="touch:min-h-11"
          disabled={busy}
          data-testid="trust-turn-off"
          onclick={onturnoff}
        >
          Turn this calendar off
        </Button>
      {:else if trust.offer === 'auto_accept'}
        <Button
          size="sm"
          class="touch:min-h-11"
          icon="check"
          disabled={busy}
          data-testid="trust-accept"
          onclick={onaccept}
        >
          Accept its matches for me
        </Button>
      {/if}
      <Button
        size="sm"
        variant="ghost"
        class="touch:min-h-11"
        disabled={busy}
        data-testid="trust-later"
        onclick={onlater}
      >
        Not now
      </Button>
    </div>
  </div>
{/if}
