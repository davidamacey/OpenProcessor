<script lang="ts">
  /**
   * Test one open-vocabulary target on one image
   * (`POST /open_vocab/test`; nothing is written). The target is any row of
   * the draft (or of the saved revision on screen); the image is a stored
   * crop's (its served `image_id` is sent) or an upload. Shows what the
   * server returned: what the gate decided, the validation, and every
   * candidate hit with what selection did with it, drawn over the image as
   * served. A segmenter failure is an error banner, never "no hits".
   */
  import Button from '$components/ui/Button.svelte';
  import { onDestroy } from 'svelte';
  import UseRecentCrop from '$components/configTest/UseRecentCrop.svelte';
  import ConfigIssueList from '$components/config/ConfigIssueList.svelte';
  import SourceImageOverlay from '$components/SourceImageOverlay.svelte';
  import { dropReasonText, hitShapes, optionLabel } from '$lib/openVocab/hitShapes';
  import { createOpenVocabTest } from '$lib/openVocab/openVocabTestController.svelte';
  import type { OpenVocabTargetBody, OpenVocabVocabulary } from '$lib/types_openVocab';
  import HitOverlay from './HitOverlay.svelte';

  interface Props {
    /** The targets of the draft, or of the saved revision being viewed. */
    targets: OpenVocabTargetBody[];
    imageMaxSide?: number;
    dedupIou?: number;
    /** The served labels for drop and gate reasons (`GET /open_vocab/schema`). */
    vocabulary: OpenVocabVocabulary;
  }

  let { targets, imageMaxSide, dedupIou, vocabulary }: Props = $props();

  const t = createOpenVocabTest();
  let index = $state(0);
  let uploadUrl = $state<string | null>(null);

  const current = $derived(targets[Math.min(index, targets.length - 1)]);

  onDestroy(() => {
    t.stop();
    if (uploadUrl) URL.revokeObjectURL(uploadUrl);
  });

  function run(): void {
    if (!current) return;
    void t.run({
      target: current,
      image_max_side: imageMaxSide,
      dedup_iou: dedupIou,
    });
  }

  function readBase64(file: File): Promise<string> {
    return new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(String(r.result).replace(/^data:[^,]*,/, ''));
      r.onerror = () => reject(r.error);
      r.readAsDataURL(file);
    });
  }

  async function pick(file: File | undefined): Promise<void> {
    if (uploadUrl) URL.revokeObjectURL(uploadUrl);
    uploadUrl = null;
    t.upload = null;
    if (!file) return;
    uploadUrl = URL.createObjectURL(file);
    t.upload = { name: file.name, base64: await readBase64(file) };
  }

  const shapes = $derived(
    t.result ? hitShapes(t.result.hits, vocabulary.drop_reasons) : [],
  );
</script>

<section
  class="surface flex flex-col gap-3 p-4 text-body"
  data-testid="open-vocab-test-panel"
  aria-label="Test a target"
>
  <h2 class="text-title font-semibold">Test a target</h2>
  <p class="text-meta text-fg-2">
    Runs one target (as drafted, saved or not) on one image and shows every candidate the
    segmenter found and what selection kept. Nothing is written.
  </p>

  {#if targets.length === 0}
    <p class="text-meta text-fg-3" data-testid="test-no-targets">
      Add a target to test it.
    </p>
  {:else}
    <div class="grid gap-2 sm:grid-cols-2">
      <label class="flex flex-col gap-1 text-meta text-fg-2">
        Target
        <select class="select select-sm" bind:value={index} data-testid="ov-test-target">
          {#each targets as tg, i (i)}
            <option value={i}>Target {i + 1}: {tg.prompt || 'untitled target'}</option>
          {/each}
        </select>
      </label>
      <label class="flex flex-col gap-1 text-meta text-fg-2">
        Image
        <select
          class="select select-sm"
          bind:value={t.source}
          data-testid="ov-test-source"
        >
          <option value="crop">A stored crop's image</option>
          <option value="upload">Upload an image</option>
        </select>
      </label>
      {#if t.source === 'crop'}
        <label class="flex flex-col gap-1 text-meta text-fg-2 sm:col-span-2">
          Crop to test on
          <span class="text-caption text-fg-3">
            Pick a recent crop, or paste the id of one you opened in Review.
          </span>
          <input
            class="input input-sm font-mono"
            bind:value={t.cropId}
            placeholder="Crop id"
            data-testid="ov-test-crop-id"
          />
        </label>
        <div class="sm:col-span-2">
          <UseRecentCrop onpick={(ids) => (t.cropId = ids[0])} />
        </div>
      {:else}
        <label class="flex flex-col gap-1 text-meta text-fg-2 sm:col-span-2">
          JPEG or PNG
          <input
            type="file"
            accept="image/jpeg,image/png"
            data-testid="ov-test-file"
            onchange={(e) => void pick((e.currentTarget as HTMLInputElement).files?.[0])}
          />
        </label>
      {/if}
      <label class="flex items-center gap-2 text-meta text-fg-2 sm:col-span-2">
        <input type="checkbox" bind:checked={t.precheck} data-testid="ov-test-precheck" />
        Run the VLM pre-check
      </label>
    </div>
    <div>
      <Button
        size="sm"
        disabled={!t.canRun}
        disabledReason={t.running
          ? 'A test is already running.'
          : 'Enter a crop id, or choose a file, to test on first.'}
        data-testid="ov-test-run"
        onclick={run}
      >
        {t.running ? 'Testing…' : 'Run test'}
      </Button>
    </div>
  {/if}

  {#if t.error}
    <p
      class="rounded border border-danger/40 bg-danger/10 px-2 py-1 text-danger-text"
      data-testid="ov-test-error"
    >
      {t.segmenterError ? `Segmenter error: ${t.error}` : t.error}
    </p>
  {/if}

  {#if t.result}
    {@const r = t.result}
    <div
      class="flex flex-col gap-3 border-t border-line pt-3"
      data-testid="ov-test-result"
    >
      <p class="text-meta text-fg-2">
        <span class="text-fg-3">Prompt</span>
        <span class="text-fg-1">{r.prompt}</span>
        <span class="ml-2 text-fg-3">Class</span>
        <span class="text-fg-1" data-testid="ov-test-class">
          {r.class_name || 'discovery'}
        </span>
        <span class="ml-2 text-fg-3">Took</span>
        <span class="text-fg-1 tabular-nums">{Math.round(r.elapsed_ms)} ms</span>
      </p>
      <p
        class="text-meta {r.gate.run ? 'text-fg-2' : 'text-warn-text'}"
        data-testid="ov-test-gate"
      >
        {#if r.gate.run}
          The gate let this run{r.gate.reason
            ? `: ${optionLabel(vocabulary.gate_reasons, r.gate.reason)}`
            : ''}.
        {:else}
          Skipped by tier {r.gate.tier ?? '?'}: {r.gate.reason
            ? optionLabel(vocabulary.gate_reasons, r.gate.reason)
            : 'no reason served'}
        {/if}
      </p>
      {#if r.validation}
        <ConfigIssueList
          issues={[...r.validation.errors, ...r.validation.warnings]}
          showField
        />
      {/if}

      {#if r.hits.length === 0}
        <p class="text-meta text-fg-2" data-testid="ov-test-no-hits">
          The segmenter returned no candidates.
        </p>
      {:else}
        <div class="overflow-x-auto scroll-cue-x">
          <table class="w-full text-left text-meta" data-testid="ov-test-hits">
            <thead class="text-fg-3">
              <tr>
                <th class="py-1 pr-3 font-normal">Hit</th>
                <th class="py-1 pr-3 font-normal">Score</th>
                <th class="py-1 pr-3 font-normal">Selected</th>
                <th class="py-1 font-normal">Dropped because</th>
              </tr>
            </thead>
            <tbody>
              {#each r.hits as h, i (i)}
                <tr
                  class="border-t border-line {h.selected ? '' : 'opacity-60'}"
                  data-testid="ov-test-hit"
                  data-selected={h.selected}
                >
                  <td class="py-1 pr-3 tabular-nums">{i + 1}</td>
                  <td class="py-1 pr-3 tabular-nums">{h.score.toFixed(2)}</td>
                  <td class="py-1 pr-3">{h.selected ? 'yes' : 'no'}</td>
                  <td class="py-1" title={h.drop_reason ?? ''}>
                    {dropReasonText(h.drop_reason, vocabulary.drop_reasons)}
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      {/if}

      <div class="max-w-xl">
        {#if t.ranOnImageId}
          <SourceImageOverlay imageId={t.ranOnImageId} extraShapes={shapes} />
        {:else if uploadUrl}
          <HitOverlay src={uploadUrl} {shapes} />
        {/if}
      </div>
    </div>
  {/if}
</section>
