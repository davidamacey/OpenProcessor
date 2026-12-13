<script lang="ts">
  /**
   * One phone: its name, the served state word, when it was last seen and last backed up, how many
   * items are backed up, waiting, failed, processing on the server or not stored, the served notes
   * and the last error, all as the server counted them (nothing is added up here).
   */
  import Badge from '$components/ui/Badge.svelte';
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { PhoneDevice } from '$contracts/ts/libraryWire';
  import { formatCount } from '$lib/format/count';
  import { formatInstant } from '$lib/format/date';

  interface Props {
    device: PhoneDevice;
    onforget: (device: PhoneDevice) => void;
  }
  let { device, onforget }: Props = $props();

  type Tone = 'success' | 'info' | 'danger' | 'warn' | 'neutral';
  /** How a served state key is coloured; the words are the served `state_label`. */
  const TONE: Record<string, Tone> = {
    backed_up: 'success',
    waiting: 'info',
    processing: 'info',
    failing: 'danger',
    not_seen: 'warn',
  };
  const tone = $derived(TONE[device.state] ?? 'neutral');
  /** The live pass, in the app's own words; an idle phone says nothing extra. The numbers are the served ones. */
  const pass = $derived(
    device.pass_state === 'running'
      ? `Backing up ${formatCount(device.in_flight)} of ${formatCount(device.pass_total)}`
      : device.pass_state === 'deferred'
        ? 'Waiting for the phone'
        : null,
  );
</script>

<li
  class="flex flex-col gap-3 rounded-card border border-line bg-surface-1 p-4"
  data-testid="phone-row"
>
  <div class="flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
    <div class="flex min-w-0 items-center gap-2">
      <Icon name="smartphone" size={18} class="shrink-0 text-fg-3" />
      <h2 class="min-w-0 truncate text-title font-semibold text-fg-1" title={device.name}>
        {device.name}
      </h2>
      <Badge {tone}>{device.state_label}</Badge>
    </div>
    <Button
      size="sm"
      icon="trash"
      aria-label="Forget {device.name}"
      data-testid="phone-forget"
      onclick={() => onforget(device)}
    >
      Forget
    </Button>
  </div>
  <dl class="grid grid-cols-2 gap-x-4 gap-y-2 text-body sm:grid-cols-4 lg:grid-cols-7">
    <div>
      <dt class="text-meta text-fg-3">Last seen</dt>
      <dd class="text-fg-1" data-testid="phone-last-seen">
        {formatInstant(device.last_seen_at)}
      </dd>
    </div>
    <div>
      <dt class="text-meta text-fg-3">Last backup</dt>
      <dd class="text-fg-1" data-testid="phone-last-backup">
        {device.last_backup_at ? formatInstant(device.last_backup_at) : 'Never'}
      </dd>
    </div>
    <div>
      <dt class="text-meta text-fg-3">Backed up</dt>
      <dd class="tabular-nums text-fg-1">{formatCount(device.backed_up)}</dd>
    </div>
    <div>
      <dt class="text-meta text-fg-3">Waiting</dt>
      <dd class="tabular-nums text-fg-1">{formatCount(device.waiting)}</dd>
    </div>
    <div>
      <dt class="text-meta text-fg-3">Failed</dt>
      <dd class="tabular-nums text-fg-1">{formatCount(device.failed)}</dd>
    </div>
    <div>
      <dt class="text-meta text-fg-3">Processing on the server</dt>
      <dd class="tabular-nums text-fg-1" data-testid="phone-processing">
        {formatCount(device.processing)}
      </dd>
    </div>
    <div>
      <dt class="text-meta text-fg-3">Not stored</dt>
      <dd class="tabular-nums text-fg-1" data-testid="phone-not-stored">
        {formatCount(device.not_stored)}
      </dd>
    </div>
  </dl>
  {#if pass}
    <p class="text-body text-info-text" role="status" data-testid="phone-pass">{pass}</p>
  {/if}
  {#if device.processing_note}
    <p class="text-body text-fg-2" data-testid="phone-processing-note">
      {device.processing_note}
    </p>
  {/if}
  {#if device.not_stored_note}
    <p class="text-body text-danger-text" data-testid="phone-not-stored-note">
      {device.not_stored_note}
    </p>
  {/if}
  {#if device.last_error}
    <p class="text-body text-danger-text" data-testid="phone-last-error">
      {device.last_error}
    </p>
  {/if}
</li>
