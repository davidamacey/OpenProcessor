<script lang="ts">
  import Disclosure from '$components/ui/Disclosure.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import { formatShortcutKey } from '$lib/keyboardDisplay';
  import KeyChips from '$components/settings/keymap/KeyChips.svelte';
  import { visibleContexts } from '$components/settings/keymap/keymapModel';
  import type { KeymapCardController } from '$components/settings/keymap/keymapCardController.svelte';

  let { ctl }: { ctl: KeymapCardController } = $props();
</script>

{#each visibleContexts(ctl.matches) as { ctx, rows } (ctx.id)}
  <Disclosure
    open={ctl.filter.trim() !== ''}
    id={`context-${ctx.id}`}
    class="mb-3 scroll-mt-20 rounded border border-line"
    summaryClass="px-3 py-2 text-meta font-semibold text-fg-2"
  >
    {#snippet summary()}{ctx.label}
      <span class="ml-1 font-normal text-fg-3">{ctx.description}</span>{/snippet}
    <table class="w-full max-w-4xl table-fixed text-meta max-md:block">
      <tbody class="max-md:block">
        {#each rows as action (action.id)}
          {@const field = `overrides.${action.id}`}
          {@const fieldIssues = ctl.issuesForField(field)}
          <tr class="border-t border-line max-md:block">
            <td
              class="w-2/5 px-3 py-1.5 text-fg-2 max-md:block max-md:w-auto max-md:pb-0"
            >
              {action.label}
              {#if !action.available}
                <span class="ml-1 text-fg-3">(no region profile in this project)</span>
              {/if}
              {#if fieldIssues.errors.length > 0}
                <div class="text-danger-text">{fieldIssues.errors.join('; ')}</div>
              {/if}
              {#if fieldIssues.warnings.length > 0}
                <div class="text-warn-text">{fieldIssues.warnings.join('; ')}</div>
              {/if}
            </td>
            <td class="px-3 py-1.5 max-md:block">
              {#if !action.modifiable}
                <span
                  class="rounded border border-line-strong px-1.5 py-0.5 text-fg-3"
                  title="This shortcut is fixed and cannot be changed."
                >
                  <Icon name="lock" size={12} class="mr-1 -mt-0.5 inline-block" />{ctl
                    .keysOf(action.id)
                    .map(formatShortcutKey)
                    .join(' / ') || '—'}
                </span>
              {:else}
                <KeyChips
                  {ctl}
                  keys={ctl.keysOf(action.id)}
                  label={action.label}
                  capturing={ctl.capturingActionId === action.id}
                  onremove={(k) => ctl.removeKey(action.id, k)}
                  onstart={() => ctl.startCapture(action.id)}
                >
                  {#snippet extra()}
                    {#if ctl.isChanged(action.id)}
                      <button
                        class="text-fg-3 underline hover:text-fg-2"
                        onclick={() => ctl.resetOneLocal(action.id)}
                      >
                        reset
                      </button>
                    {/if}
                  {/snippet}
                </KeyChips>
              {/if}
            </td>
          </tr>
        {/each}
      </tbody>
    </table>
  </Disclosure>
{/each}
