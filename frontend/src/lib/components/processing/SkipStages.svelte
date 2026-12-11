<script lang="ts">
  /**
   * "Skip for this run": a compact list of the stages the project's Processing choice has on,
   * each a checkbox. A ticked stage is left out of this run (or, on a source, of every scan);
   * the project's choice itself is not changed. The rows and the "Also skips" sentences come
   * from the served choice; nothing here knows which stage needs which. When the choice cannot
   * be read, nothing is drawn and the run uses the project's choice as it is.
   */
  import Disclosure from '$components/ui/Disclosure.svelte';
  import type { StageRow } from '$contracts/ts/curationWire';
  import { getProcessing } from '$lib/api_processing';
  import type { StageName } from '$lib/processing/skipStages';

  interface Props {
    /** The ticked stages; the dialog turns them into the request's `stages` field. */
    skipped?: StageName[];
    /** The lead of the heading: "this run" for a run, "every scan" for a source. */
    scope?: string;
    disabled?: boolean;
    /** Why the list cannot be changed right now (shown instead of the list). */
    unavailable?: string;
  }
  let {
    skipped = $bindable([]),
    scope = 'this run',
    disabled = false,
    unavailable,
  }: Props = $props();

  let rows = $state.raw<StageRow[]>([]);

  $effect(() => {
    const ctrl = new AbortController();
    // `getProcessing` throws at once when no project is open; that too leaves the list out.
    Promise.resolve()
      .then(() => getProcessing(ctrl.signal))
      .then((view) => (rows = view.stage_rows.filter((r) => r.on && r.available)))
      .catch(() => (rows = []));
    return () => ctrl.abort();
  });

  const labels = $derived(Object.fromEntries(rows.map((r) => [r.stage, r.label])));

  function toggle(stage: StageName, on: boolean): void {
    skipped = on ? [...skipped, stage] : skipped.filter((s) => s !== stage);
  }
</script>

{#if rows.length > 0}
  <Disclosure class="text-meta text-fg-2" data-testid="skip-stages">
    {#snippet summary()}
      <span class="flex flex-col">
        <span>
          Skip for {scope}{skipped.length > 0 ? ` (${skipped.length})` : ''}
        </span>
        <span class="text-caption text-fg-3">
          Leave stages out without changing the project's Processing choice.
        </span>
      </span>
    {/snippet}
    {#if unavailable}
      <p class="mt-2 text-meta text-fg-2" data-testid="skip-stages-unavailable">
        {unavailable}
      </p>
    {:else}
      <ul class="mt-2 flex flex-col gap-1 rounded border border-line p-3">
        {#each rows as row (row.stage)}
          <li>
            <label class="flex items-start gap-2 touch:min-h-11">
              <input
                type="checkbox"
                class="mt-0.5"
                checked={skipped.includes(row.stage)}
                {disabled}
                data-testid="skip-stage-{row.stage}"
                onchange={(e) => toggle(row.stage, e.currentTarget.checked)}
              />
              <span class="min-w-0">
                <span class="block text-body text-fg-1">{row.label}</span>
                {#if skipped.includes(row.stage) && row.needed_by.length > 0}
                  <span
                    class="block text-meta text-fg-3"
                    data-testid="skip-also-{row.stage}"
                  >
                    Also skips: {row.needed_by.map((s) => labels[s] ?? s).join(', ')}.
                  </span>
                {/if}
              </span>
            </label>
          </li>
        {/each}
      </ul>
    {/if}
  </Disclosure>
{/if}
