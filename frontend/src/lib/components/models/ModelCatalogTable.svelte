<script lang="ts">
  /**
   * The models of the server, grouped and ordered as served. The rows are cards, not table cells,
   * so a narrow screen shows the same facts without sideways scrolling.
   */
  import type { ComponentProps } from 'svelte';
  import ModelCatalogRow from './ModelCatalogRow.svelte';
  import type { CatalogGroup, CatalogModel } from '$lib/models/modelCatalog';

  type RowProps = ComponentProps<typeof ModelCatalogRow>;
  type Shared = Omit<RowProps, 'model' | 'on' | 'nameOf'>;

  interface Props extends Shared {
    groups: CatalogGroup[];
    models: CatalogModel[];
    isOn: (model: CatalogModel) => boolean;
  }
  let { groups, models, isOn, ...row }: Props = $props();

  const uid = $props.id();
  const nameOf = (name: string) =>
    models.find((m) => m.name === name)?.display_name ?? name;
  const shown = $derived(
    groups
      .map((g) => ({ ...g, models: models.filter((m) => m.group === g.key) }))
      .filter((g) => g.models.length > 0),
  );
</script>

<div class="flex flex-col gap-6" data-testid="model-catalog">
  {#each shown as g (g.key)}
    <section class="flex flex-col gap-2" aria-labelledby="{uid}-{g.key}">
      <div>
        <h2 id="{uid}-{g.key}" class="text-title font-semibold text-fg-1">{g.title}</h2>
        <p class="text-meta text-fg-2">{g.help}</p>
      </div>
      <ul class="flex flex-col gap-2">
        {#each g.models as m (m.name)}
          <ModelCatalogRow {...row} {nameOf} model={m} on={isOn(m)} />
        {/each}
      </ul>
    </section>
  {/each}
</div>
