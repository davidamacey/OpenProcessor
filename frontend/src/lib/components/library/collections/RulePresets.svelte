<script lang="ts">
  /**
   * Ready-made rules for a new smart album: one chip per served preset (its title, with its
   * help line below once chosen). Choosing one hands its rule up; the person can still change
   * every test. A failed read says why and offers Retry; the editor works without presets.
   */
  import Button from '$components/ui/Button.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { RulePreset } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { getRulePresets } from '$lib/api_libraryBrowse';

  interface Props {
    onpick: (preset: RulePreset) => void;
    /** A preset to choose as soon as the list is read (from the address). */
    initialId?: string | null;
  }
  let { onpick, initialId = null }: Props = $props();

  let status = $state<'loading' | 'ready' | 'failed'>('loading');
  let error = $state<string | null>(null);
  let presets = $state.raw<RulePreset[]>([]);
  let chosen = $state<string | null>(null);
  let attempt = $state(0);

  $effect(() => {
    void attempt;
    const ctrl = new AbortController();
    status = 'loading';
    getRulePresets(ctrl.signal).then(
      (got) => {
        presets = got.presets;
        status = 'ready';
        const start = got.presets.find((p) => p.preset_id === initialId);
        if (start && chosen === null) {
          chosen = start.preset_id;
          onpick(start);
        }
      },
      (e) => {
        if (ctrl.signal.aborted) return;
        error = apiErrorText(e);
        status = 'failed';
      },
    );
    return () => ctrl.abort();
  });

  const help = $derived(presets.find((p) => p.preset_id === chosen)?.help);
</script>

{#if status === 'loading'}
  <div data-testid="rule-presets-loading"><Skeleton lines={1} /></div>
{:else if status === 'failed'}
  <p
    class="flex flex-wrap items-center gap-2 text-body text-fg-2"
    data-testid="rule-presets-failed"
  >
    {error}
    <Button size="sm" onclick={() => attempt++}>Retry</Button>
  </p>
{:else if presets.length > 0}
  <div class="flex flex-col gap-1" data-testid="rule-presets">
    <p class="text-meta text-fg-2">Start from a preset</p>
    <ul class="flex flex-wrap gap-2">
      {#each presets as preset (preset.preset_id)}
        <li>
          <button
            type="button"
            class="chip {chosen === preset.preset_id ? 'chip-accent' : ''} touch:min-h-11"
            aria-pressed={chosen === preset.preset_id}
            title={preset.help}
            data-testid="rule-preset"
            onclick={() => {
              chosen = preset.preset_id;
              onpick(preset);
            }}
          >
            {preset.title}
          </button>
        </li>
      {/each}
    </ul>
    {#if help}
      <p class="text-caption text-fg-3" data-testid="rule-preset-help">{help}</p>
    {/if}
  </div>
{/if}
