<script lang="ts">
  import Button from '$components/ui/Button.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  /**
   * `/settings/models/new-endpoint` — register a VLM endpoint
   * (any_domain_plan.md §7.8.5; w9/w10 UI plan
   * §3.3). The form is the served schema seeded from each row's default;
   * the name is checked with the draft so a taken or malformed one shows
   * the server's own issue before Create. No key input: a key is a host
   * secret, named by reference.
   */
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import ConfigGate from '$components/config/ConfigGate.svelte';
  import ConfigIssueList from '$components/config/ConfigIssueList.svelte';
  import VlmEndpointForm from '$components/vlm/VlmEndpointForm.svelte';
  import VlmProbePanel from '$components/vlm/VlmProbePanel.svelte';
  import { issuesForField } from '$lib/config/validationIssues';
  import { projectHref } from '$lib/projectPaths';
  import { vlmAvailability } from '$lib/vlm/vlmAvailability.svelte';
  import { createVlmEndpointCreator } from '$lib/vlm/vlmEndpointCreateController.svelte';
  import { keyboardStore } from '$stores/keyboard.svelte';
  import { toastStore } from '$stores/toast.svelte';

  $effect(() => {
    keyboardStore.setScope('settings');
  });

  const creator = createVlmEndpointCreator();

  $effect(() => {
    if (vlmAvailability.available !== true) return;
    void creator.load();
    return () => creator.stop();
  });

  const counts = $derived({
    errors: creator.report?.errors.length ?? 0,
    warnings: creator.report?.warnings.length ?? 0,
  });

  async function doCreate(): Promise<void> {
    const doc = await creator.create();
    if (!doc) return;
    toastStore.success(`Created ${doc.name}`);
    await goto(
      resolve(projectHref(`/settings/models/vlm/${encodeURIComponent(doc.name)}`)),
    );
  }
</script>

<div class="@container flex flex-col gap-4">
  <PageHeader
    title="New VLM endpoint"
    back={{ label: 'Models and VLM', href: projectHref('/settings/models') }}
  />

  <ConfigGate
    store={vlmAvailability}
    what="VLM models"
    unavailableText="VLM endpoint management is not available on this backend."
    testid="vlm-unavailable"
  >
    {#if creator.loadError}
      <p class="text-body text-danger-text" data-testid="vlm-load-error">
        {creator.loadError}
      </p>
    {:else if !creator.schema}
      <p class="text-body text-fg-3">Loading…</p>
    {:else}
      <div class="grid gap-4 @4xl:grid-cols-[minmax(0,1fr)_20rem]">
        <section
          class="surface flex min-w-0 flex-col gap-4 p-4"
          aria-label="Endpoint fields"
        >
          <label class="flex flex-col gap-1 text-meta text-fg-2">
            Name
            <input
              class="input input-sm max-w-md font-mono text-body"
              value={creator.name}
              data-testid="vlm-new-name"
              oninput={(e) =>
                creator.setName((e.currentTarget as HTMLInputElement).value)}
            />
          </label>
          <ConfigIssueList issues={issuesForField(creator.report, 'name')} />
          <label class="flex flex-col gap-1 text-meta text-fg-2">
            Description
            <input
              class="input input-sm max-w-md text-body"
              value={creator.description}
              oninput={(e) =>
                creator.setDescription((e.currentTarget as HTMLInputElement).value)}
            />
          </label>

          {#if creator.checks.facts?.sends_images_externally}
            <div
              class="rounded border border-danger/40 bg-danger/10 px-3 py-2 text-body text-danger-text"
              data-testid="vlm-external-banner"
            >
              This endpoint sends crops outside this deployment.
            </div>
          {/if}

          <VlmEndpointForm
            schema={creator.schema}
            body={creator.draftBody}
            report={creator.report}
            list={creator.list}
            catalog={creator.catalog}
            onchange={(field, value) => creator.setField(field, value)}
          />
        </section>

        <aside
          class="order-first flex min-w-0 flex-col gap-4 @4xl:sticky @4xl:top-4 @4xl:order-none @4xl:self-start"
        >
          <section class="surface flex flex-col gap-2 p-4 text-body" aria-label="Create">
            <div
              class="flex flex-wrap items-center gap-2 text-meta"
              data-testid="report-counts"
            >
              <span class={counts.errors > 0 ? 'text-danger-text' : 'text-fg-2'}>
                {counts.errors} error{counts.errors === 1 ? '' : 's'}
              </span>
              <span class={counts.warnings > 0 ? 'text-warn-text' : 'text-fg-2'}>
                {counts.warnings} warning{counts.warnings === 1 ? '' : 's'}
              </span>
              {#if creator.validating}<span class="text-fg-3">checking…</span>{/if}
            </div>
            {#if creator.validateError}
              <p class="text-meta text-danger-text">
                Could not check the draft: {creator.validateError}
              </p>
            {/if}
            <div class="flex flex-wrap gap-2">
              <Button
                variant="primary"
                size="sm"
                disabled={!creator.canCreate}
                disabledReason={creator.createBlockedReason ?? undefined}
                data-testid="vlm-create"
                onclick={() => void doCreate()}
              >
                {creator.creating ? 'Creating…' : 'Create'}
              </Button>
              <button
                type="button"
                class="btn btn-sm"
                disabled={creator.checks.testing}
                data-testid="vlm-test-connection"
                onclick={() => void creator.testConnection()}
              >
                {creator.checks.testing ? 'Testing…' : 'Test connection'}
              </button>
            </div>
            {#if creator.createBlockedReason && !creator.creating}
              <p class="text-meta text-fg-2" data-testid="vlm-create-reason">
                {creator.createBlockedReason}
              </p>
            {/if}
            {#if creator.createError}
              <p class="text-meta text-danger-text" data-testid="vlm-create-error">
                {creator.createError}
              </p>
            {/if}
            {#if creator.createReport}
              <ConfigIssueList
                issues={[
                  ...creator.createReport.errors,
                  ...creator.createReport.warnings,
                ]}
                showField
              />
            {/if}
            {#if creator.checks.testError}
              <p class="text-meta text-danger-text" data-testid="vlm-test-error">
                {creator.checks.testError}
              </p>
            {/if}
            {#if creator.checks.probe}
              <VlmProbePanel probe={creator.checks.probe} />
            {/if}
          </section>
        </aside>
      </div>
    {/if}
  </ConfigGate>
</div>
