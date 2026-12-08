<script lang="ts">
  import ScrollRegion from '$components/ui/ScrollRegion.svelte';
  /**
   * Test-on-crop for one pack (`POST /prompt_packs/test`). Absent unless the served schema marks a call
   * `testable`. Shows exactly what the server returns: the pack and VLM
   * that ran, the prompt it built, the raw reply, each crop's parsed
   * answer (or served skip reason) and the preview item.
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import { getThumbUrl } from '$lib/api_cropRead';
  import { createPackTest } from '$lib/packs/packTestController.svelte';
  import type { PackTestCall } from '$lib/types_configTest';
  import type { PackSchemaCall, PromptPackBody } from '$lib/types_packs';
  import UseRecentCrop from '$components/configTest/UseRecentCrop.svelte';
  import ConfigIssueList from '$components/config/ConfigIssueList.svelte';
  import TestPreviewItem from '$components/config/TestPreviewItem.svelte';
  import TestRefs from '$components/configTest/TestRefs.svelte';
  import TestRunOutcome from '$components/configTest/TestRunOutcome.svelte';
  import TestVlmPicker from '$components/configTest/TestVlmPicker.svelte';

  interface Props {
    calls: PackSchemaCall[];
    name: string;
    /** The saved revision on screen (null for builtin/file packs). */
    revision: number | null;
    /** True when there is no draft to test (read-only pack, or a
     *  revision being viewed): only the saved source is offered. */
    savedOnly: boolean;
    draft: PromptPackBody;
  }

  let { calls, name, revision, savedOnly, draft }: Props = $props();

  const t = createPackTest();
  const testable = $derived(calls.filter((c) => c.testable));

  $effect(() => {
    if (t.call === '' && testable.length > 0) t.call = testable[0]!.id as PackTestCall;
  });
  $effect(() => {
    t.setSavedOnly(savedOnly);
  });
  $effect(() => () => t.stop());

  function run(): void {
    void t.run({ name, revision, draft });
  }
</script>

{#if testable.length > 0}
  <section
    class="surface flex flex-col gap-3 p-4 text-body"
    data-testid="pack-test-panel"
    aria-label="Test on a crop"
  >
    <h2 class="text-title font-semibold">Test on a crop</h2>
    <p class="text-meta text-fg-2">
      Runs one call on real crops and shows what the VLM answered. Nothing is written.
    </p>
    <div class="grid gap-2 sm:grid-cols-2">
      <label class="flex flex-col gap-1 text-meta text-fg-2">
        Call
        <select class="select select-sm" bind:value={t.call} data-testid="test-call">
          {#each testable as c (c.id)}
            <option value={c.id}>{c.label}</option>
          {/each}
        </select>
      </label>
      <label class="flex flex-col gap-1 text-meta text-fg-2">
        Pack version
        <select class="select select-sm" bind:value={t.source} data-testid="test-source">
          {#if !savedOnly}<option value="draft">Unsaved draft</option>{/if}
          <option value="saved">
            {revision == null ? 'Saved pack' : `Saved revision ${revision}`}
          </option>
        </select>
      </label>
      <label class="flex flex-col gap-1 text-meta text-fg-2 sm:col-span-2">
        Crops to test on
        <span class="text-caption text-fg-3">
          Pick some recent crops, or paste ids of crops you opened in Review, separated by
          commas or spaces.
        </span>
        <input
          class="input input-sm font-mono {t.missingCropIds.length > 0
            ? 'border-danger'
            : ''}"
          bind:value={t.cropIdsText}
          placeholder="Crop ids"
          aria-invalid={t.missingCropIds.length > 0}
          data-testid="test-crop-ids"
        />
        {#if t.missingCropIds.length > 0}
          <span class="text-danger-text" data-testid="test-missing-ids">
            Not found:
            {#each t.missingCropIds as id, i (id)}<code>{id}</code>{i <
              t.missingCropIds.length - 1
                ? ', '
                : ''}{/each}
          </span>
        {/if}
      </label>
      <div class="sm:col-span-2">
        <UseRecentCrop count={3} onpick={(ids) => (t.cropIdsText = ids.join(', '))} />
      </div>
      <label class="flex flex-col gap-1 text-meta text-fg-2">
        Boxes on the crop
        <select class="select select-sm" bind:value={t.useRegionBox}>
          <option value="">Server default</option>
          <option value="current">current: every stored box, numbered</option>
          <option value="none">none: no boxes</option>
        </select>
      </label>
      <div class="sm:col-span-2">
        <TestVlmPicker
          selection={t.vlmSelection}
          disabled={t.running}
          onchange={(next) => {
            t.vlmSelection = next;
          }}
        />
      </div>
    </div>
    <TestRunOutcome {t} onrun={run}>
      {#snippet result(r)}
        <TestRefs pack={r.pack} vlm={r.vlm} latencyMs={r.latency_ms} />
        <p class="text-meta" data-testid="test-parse-status">
          {#if r.parse_ok}
            <span class="rounded border border-success/40 px-1.5 text-success-text">
              parsed
            </span>
          {:else}
            <span class="rounded border border-danger/40 px-1.5 text-danger-text">
              not parsed
            </span>
            {#if r.parse_error}<span class="ml-1 text-danger-text">
                {r.parse_error}
              </span>{/if}
          {/if}
        </p>
        {#if r.validation}
          <ConfigIssueList
            issues={[...r.validation.errors, ...r.validation.warnings]}
            showField
          />
        {/if}
        <Disclosure summaryClass="text-meta text-fg-2">
          {#snippet summary()}Prompt sent{/snippet}
          <p class="mt-1 text-caption text-fg-3">System</p>
          <ScrollRegion
            tag="pre"
            label="Prompt system text"
            class="max-h-60 overflow-auto rounded bg-surface-1 p-2 text-caption whitespace-pre-wrap"
            data-testid="test-prompt-system"
          >
            {r.prompt.system ?? ''}
          </ScrollRegion>
          <p class="mt-1 text-caption text-fg-3">User</p>
          <ScrollRegion
            tag="pre"
            label="Prompt user text"
            class="max-h-60 overflow-auto rounded bg-surface-1 p-2 text-caption whitespace-pre-wrap"
            data-testid="test-prompt-user"
          >
            {r.prompt.user_text ?? ''}
          </ScrollRegion>
        </Disclosure>
        <div>
          <p class="text-meta text-fg-3">Raw reply</p>
          <ScrollRegion
            tag="pre"
            label="Raw reply"
            class="max-h-60 overflow-auto rounded bg-surface-1 p-2 text-caption whitespace-pre-wrap"
            data-testid="test-raw-reply"
          >
            {r.raw_reply ?? ''}
          </ScrollRegion>
        </div>
        {#if r.reasoning}
          <div>
            <p class="text-meta text-fg-3">Reasoning</p>
            <ScrollRegion
              tag="pre"
              label="Reasoning"
              class="max-h-40 overflow-auto rounded bg-surface-1 p-2 text-caption whitespace-pre-wrap"
            >
              {r.reasoning}
            </ScrollRegion>
          </div>
        {/if}
        {#each r.results as res, idx (res.crop_id + ':' + (res.box_id ?? '') + ':' + idx)}
          <article
            class="flex flex-col gap-2 rounded border border-line p-3"
            data-testid="test-result-item"
            data-crop-id={res.crop_id}
          >
            <div class="flex flex-wrap items-center gap-2 text-meta">
              <img
                src={getThumbUrl(res.thumbnail_url, 96)}
                alt="crop {res.crop_id}"
                class="h-12 w-12 rounded object-cover"
              />
              <code>{res.crop_id}</code>
              {#if res.box_id}<code class="text-fg-2">{res.box_id}</code>{/if}
            </div>
            {#if res.skipped}
              <p class="text-meta text-warn-text" data-testid="test-skipped">
                {res.skipped}
              </p>
            {:else if res.parsed != null}
              <ScrollRegion
                tag="pre"
                label="Parsed reply"
                class="max-h-48 overflow-auto rounded bg-surface-1 p-2 text-caption"
                data-testid="test-parsed"
              >
                {JSON.stringify(res.parsed, null, 2)}
              </ScrollRegion>
            {/if}
            {#if res.preview}
              <p class="text-caption text-fg-3">The item as this reply would leave it</p>
              <TestPreviewItem preview={res.preview} />
              <Disclosure summaryClass="text-caption text-fg-2">
                {#snippet summary()}preview_item{/snippet}
                <ScrollRegion
                  tag="pre"
                  label="Preview item"
                  class="max-h-60 overflow-auto rounded bg-surface-1 p-2 text-caption"
                >
                  {JSON.stringify(res.preview_item, null, 2)}
                </ScrollRegion>
              </Disclosure>
            {/if}
          </article>
        {/each}
      {/snippet}
    </TestRunOutcome>
  </section>
{/if}
