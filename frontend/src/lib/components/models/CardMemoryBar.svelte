<script lang="ts">
  /**
   * The card the engine runs on, from the served figures: its total, what the engine holds, what it
   * keeps in reserve and what is free for models. A figure that is not served reads "not known" and
   * draws no bar. Other services on the card are named in words; they have no figures.
   */
  import { formatMib } from '$lib/format/bytes';
  import type { CatalogCard } from '$lib/models/modelCatalog';

  let { card }: { card: CatalogCard } = $props();

  const headingId = $props.id();
  const share = (mib: number | null, total: number) =>
    `${Math.min(100, ((mib ?? 0) / total) * 100).toFixed(4)}%`;
  const figures = $derived([
    { label: 'Card total', value: formatMib(card.total_mib), swatch: '' },
    {
      label: 'Held by the engine',
      value: formatMib(card.engine_mib),
      swatch: 'bg-accent',
    },
    { label: 'Kept in reserve', value: formatMib(card.reserve_mib), swatch: 'bg-warn' },
    {
      label: 'Free for models',
      value: formatMib(card.free_for_models_mib),
      swatch: 'bg-surface-3',
    },
  ]);
</script>

<section
  class="surface flex flex-col gap-3 p-4"
  aria-labelledby={headingId}
  data-testid="card-memory"
>
  <h2 id={headingId} class="text-title font-semibold text-fg-1">
    Card memory{card.name ? `: ${card.name}` : ''}
  </h2>

  {#if card.total_mib !== null && card.total_mib > 0}
    <div class="flex h-2 overflow-hidden rounded-full bg-surface-3" aria-hidden="true">
      {#if card.engine_mib !== null}
        <span
          class="bg-accent"
          style:width={share(card.engine_mib, card.total_mib)}
          data-testid="card-memory-engine"
        ></span>
      {/if}
      <span class="bg-warn" style:width={share(card.reserve_mib, card.total_mib)}></span>
    </div>
  {/if}

  <dl class="grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-4">
    {#each figures as f (f.label)}
      <div>
        <dt class="flex items-center gap-1.5 text-meta text-fg-2">
          {#if f.swatch}
            <span class="size-2 shrink-0 rounded-full {f.swatch}" aria-hidden="true"
            ></span>
          {/if}
          {f.label}
        </dt>
        <dd class="text-body tabular-nums text-fg-1">{f.value}</dd>
      </div>
    {/each}
  </dl>

  <p class="text-meta text-fg-2">{card.words}</p>
  {#each card.services as s (s.name)}
    <p class="text-meta text-warn-text">{s.words}</p>
  {/each}
</section>
