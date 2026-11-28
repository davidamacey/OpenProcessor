<script lang="ts">
  import ScrollRegion from '$components/ui/ScrollRegion.svelte';
  /**
   * The served response of the last confirmed next step. Rendered
   * generically: a `status` string becomes the chip, every other scalar is
   * a key/value row, nested or long values sit in a collapsed disclosure.
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import { combineLabel, reportCell } from '$lib/combine/combineText';

  interface Props {
    action: string;
    result: unknown;
  }
  let { action, result }: Props = $props();

  const LONG = 80;
  const obj = $derived(
    result && typeof result === 'object' && !Array.isArray(result)
      ? (result as Record<string, unknown>)
      : null,
  );
  const status = $derived(typeof obj?.status === 'string' ? obj.status : null);
  const entries = $derived(
    Object.entries(obj ?? {}).filter(([k]) => !(k === 'status' && status !== null)),
  );
  const isCollapsed = (v: unknown): boolean =>
    (v !== null && typeof v === 'object') || (typeof v === 'string' && v.length > LONG);
  const inline = $derived(entries.filter(([, v]) => !isCollapsed(v)));
  const collapsed = $derived(entries.filter(([, v]) => isCollapsed(v)));
</script>

<section
  class="space-y-1 rounded border border-line p-3"
  data-testid="combine-step-result"
>
  <div class="flex flex-wrap items-center gap-2">
    <h2 class="text-body font-semibold text-fg-1">Last next step</h2>
    <span class="text-meta text-fg-2" data-testid="combine-step-result-action">
      {combineLabel(action)}
    </span>
    <span
      class="rounded bg-surface-2 px-1.5 py-0.5 text-meta text-fg-1"
      data-testid="combine-step-result-status"
    >
      {status ? combineLabel(status) : 'Done'}
    </span>
  </div>
  {#if inline.length > 0}
    <dl class="grid grid-cols-[max-content_1fr] gap-x-3 gap-y-0.5 text-meta">
      {#each inline as [k, v] (k)}
        <dt class="text-fg-3">{combineLabel(k)}</dt>
        <dd class="text-fg-1" data-result-key={k}>{reportCell(v)}</dd>
      {/each}
    </dl>
  {/if}
  {#each collapsed as [k, v] (k)}
    <Disclosure
      data-testid="combine-step-result-detail"
      class="text-meta"
      summaryClass="text-fg-2"
    >
      {#snippet summary()}{combineLabel(k)}{/snippet}
      <ScrollRegion tag="pre" label={combineLabel(k)} class="mt-1 text-fg-2">
        {typeof v === 'string' ? v : JSON.stringify(v, null, 2)}
      </ScrollRegion>
    </Disclosure>
  {/each}
  {#if obj === null}
    <p class="text-meta text-fg-2">{reportCell(result)}</p>
  {/if}
</section>
