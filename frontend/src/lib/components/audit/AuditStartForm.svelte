<!--
  Draw an audit sample. Both inputs are optional: an empty one is not sent
  and the server default applies. A refusal (409 audit_no_candidates, 422)
  is shown as served; the served per-class strata of the last draw follow.
-->
<script lang="ts">
  import Button from '$components/ui/Button.svelte';
  import type { AuditController } from '$lib/labelConfirmation/auditController.svelte';

  interface Props {
    audit: AuditController;
  }
  let { audit }: Props = $props();

  function num(e: Event): number | null {
    const v = (e.currentTarget as HTMLInputElement).valueAsNumber;
    return Number.isNaN(v) ? null : v;
  }
</script>

<section class="surface flex flex-col gap-3 p-4" data-testid="audit-start">
  <div>
    <h2 class="text-title font-semibold">Draw a sample</h2>
    <p class="text-meta text-fg-2">
      Picks machine-labelled crops that no human has validated, spread over the detector's
      classes. Labelling them (in Review or from the list below) is what measures the
      detector and the VLM. Drawing a sample never changes a class.
    </p>
  </div>
  <div class="flex flex-wrap items-start gap-3">
    <label class="flex flex-col gap-1 text-meta text-fg-2">
      Sample size
      <input
        class="input w-44"
        type="number"
        min="1"
        step="50"
        placeholder="Standard amount"
        aria-describedby="audit-sample-size-help"
        value={audit.sampleSize ?? ''}
        oninput={(e) => (audit.sampleSize = num(e))}
        data-testid="audit-sample-size"
      />
      <span id="audit-sample-size-help" class="text-caption text-fg-3">
        How many crops to draw in all.
      </span>
    </label>
    <label class="flex flex-col gap-1 text-meta text-fg-2">
      Crops per class
      <input
        class="input w-44"
        type="number"
        min="1"
        step="5"
        placeholder="Standard amount"
        aria-describedby="audit-min-per-class-help"
        value={audit.minPerClass ?? ''}
        oninput={(e) => (audit.minPerClass = num(e))}
        data-testid="audit-min-per-class"
      />
      <span id="audit-min-per-class-help" class="text-caption text-fg-3">
        The fewest crops to draw for any one class.
      </span>
    </label>
    <!-- The hidden line gives the button the height of the labels, so it sits level with the inputs, not their help text. -->
    <div class="flex flex-col gap-1 max-sm:w-full">
      <span class="invisible text-meta max-sm:hidden" aria-hidden="true">Draw</span>
      <Button
        variant="primary"
        class="max-sm:w-full"
        loading={audit.starting}
        onclick={() => void audit.start()}
        data-testid="audit-start-button"
      >
        {audit.starting ? 'Drawing…' : 'Draw sample'}
      </Button>
    </div>
  </div>

  {#if audit.startLines.length > 0}
    <div
      class="rounded border border-danger/40 bg-danger/10 px-3 py-2 text-meta text-danger-text"
      data-testid="audit-start-error"
    >
      {#each audit.startLines as line (line)}
        <p>{line}</p>
      {/each}
    </div>
  {/if}

  {#if audit.started}
    {@const s = audit.started}
    <div class="flex flex-col gap-1 text-meta text-fg-2" data-testid="audit-started">
      <p>Drew {s.sampled} of the {s.requested} requested crops.</p>
      <ul class="flex flex-wrap gap-1.5">
        {#each s.strata as st (st.detector_class)}
          <li
            class="rounded border px-1.5 py-0.5 {st.short_of_floor
              ? 'border-warn/40 bg-warn/10 text-warn-text'
              : 'border-line-strong text-fg-2'}"
            title={st.short_of_floor
              ? `The budget left ${st.detector_class} fewer than ${s.min_per_class} crops although more exist.`
              : ''}
            data-testid="audit-stratum"
            data-short={st.short_of_floor}
          >
            {st.detector_class}: {st.sampled} of {st.available}
          </li>
        {/each}
      </ul>
    </div>
  {/if}
</section>
