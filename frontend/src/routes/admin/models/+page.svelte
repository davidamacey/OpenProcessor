<script lang="ts">
  /**
   * `/admin/models`: every model of the server, the card they share and the switch for each, with
   * the detector upload behind a button. The server decides what is offered, locked or refused and
   * words it; a non-administrator is refused there.
   */
  import { onMount } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import AddDetectorForm from '$components/models/AddDetectorForm.svelte';
  import CardMemoryBar from '$components/models/CardMemoryBar.svelte';
  import ModelCatalogTable from '$components/models/ModelCatalogTable.svelte';
  import Button from '$components/ui/Button.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { apiErrorText } from '$lib/api_errors';
  import { ingestPolicyHref } from '$lib/detector/detectorToAdd';
  import { ModelCatalogController } from '$lib/models/modelCatalogController.svelte';
  import { hubProject } from '$lib/settings/hubProject';
  import { capabilitiesStore } from '$stores/capabilities.svelte';
  import { projectsStore } from '$stores/projects.svelte';

  const uid = $props.id();
  const panelId = `${uid}-add`;
  const ctl = new ModelCatalogController();

  let adding = $state(false);
  /** The form stays mounted once opened, so closing it does not stop following an upload. */
  let opened = $state(false);
  let toDelete = $state<string | null>(null);

  const catalog = $derived(ctl.catalog);
  const nameOf = (name: string) =>
    catalog?.models.find((m) => m.name === name)?.display_name ?? name;

  function toggleAdd(): void {
    adding = !adding;
    opened = true;
  }

  function confirmDelete(): void {
    const name = toDelete;
    toDelete = null;
    if (name) void ctl.deleteModel(name);
  }

  /** The ingest profiles of the picked library or project, with the detector chosen there. */
  function useInProcessing(name: string, slug: string): void {
    void goto(resolve(ingestPolicyHref(name, slug) as '/'));
  }

  onMount(() => {
    void capabilitiesStore.ensure();
    void ctl.load();
    return () => ctl.dispose();
  });
</script>

<div class="flex flex-col gap-4">
  <PageHeader
    title="Models"
    description="Every model of this server: what it is for, what it holds on the card and whether it is on."
  >
    {#snippet actions()}
      <Button
        variant="primary"
        icon="plus"
        class="max-sm:min-h-11"
        aria-expanded={adding}
        aria-controls={panelId}
        data-testid="add-detector-open"
        onclick={toggleAdd}
      >
        Add a detector
      </Button>
    {/snippet}
  </PageHeader>

  <section
    id={panelId}
    class="surface flex flex-col gap-3 p-4"
    aria-label="Add a detector"
    hidden={!adding}
  >
    {#if opened}
      <div>
        <h2 class="text-title font-semibold text-fg-1">Add a detector</h2>
        <p class="text-meta text-fg-2">Your own box detector, a .pt or .onnx file.</p>
      </div>
      <AddDetectorForm onfinished={() => void ctl.load()} />
    {/if}
  </section>

  {#if !catalog}
    {#if ctl.loadError}
      <ErrorState
        title="Could not load the models"
        error={ctl.loadError}
        onretry={() => void ctl.load()}
      />
    {:else}
      <div data-testid="models-loading"><Skeleton lines={8} /></div>
    {/if}
  {:else}
    <CardMemoryBar card={catalog.card} />

    <div class="flex flex-col gap-1 text-meta text-fg-2">
      <p>{catalog.applies_words}</p>
      <p>{catalog.upload_words}</p>
    </div>

    {#if ctl.loadError}
      <p class="text-body text-danger-text" role="alert" data-testid="models-stale">
        Could not read the models again: {apiErrorText(ctl.loadError)}
      </p>
    {/if}
    <!-- An answer is on its model's row; a deleted model has none left. -->
    <p class="text-meta text-fg-2" role="status" data-testid="model-action-note">
      {ctl.answer && !catalog.models.some((m) => m.name === ctl.answer?.name)
        ? ctl.answer.words
        : ''}
    </p>

    <ModelCatalogTable
      groups={catalog.groups}
      models={catalog.models}
      isOn={(m) => ctl.isOn(m)}
      saving={ctl.saving}
      busy={ctl.busy}
      answer={ctl.answer}
      projects={projectsStore.selectable}
      defaultSlug={hubProject()?.slug ?? null}
      ontoggle={(n, on) => void ctl.setOn(n, on)}
      onload={(n) => void ctl.loadModel(n)}
      onunload={(n) => void ctl.unloadModel(n)}
      ondelete={(n) => (toDelete = n)}
      onuse={useInProcessing}
    />
    {#if catalog.more_not_listed}
      <p class="text-meta text-fg-2">This server has more models than are listed here.</p>
    {/if}
  {/if}

  {#if toDelete}
    <ConfirmDialog
      title="Delete {nameOf(toDelete)}"
      confirmLabel="Delete model"
      danger
      onconfirm={confirmDelete}
      oncancel={() => (toDelete = null)}
    >
      <p>
        {nameOf(toDelete)} is unloaded and its files are removed from this installation.
      </p>
    </ConfirmDialog>
  {/if}
</div>
