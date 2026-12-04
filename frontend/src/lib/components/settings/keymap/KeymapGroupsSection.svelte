<script lang="ts">
  import Disclosure from '$components/ui/Disclosure.svelte';
  import KeyChips from '$components/settings/keymap/KeyChips.svelte';
  import {
    contextLabel,
    groupHelp,
    groupLabel,
    groupMembers,
    visibleGroups,
  } from '$components/settings/keymap/keymapModel';
  import type { KeymapCardController } from '$components/settings/keymap/keymapCardController.svelte';

  let { ctl }: { ctl: KeymapCardController } = $props();
</script>

{#each visibleGroups(ctl.matches) as g (g)}
  {@const members = groupMembers(g)}
  {@const canonical = ctl.groupCanonicalKeys(g)}
  {@const help = groupHelp(g)}
  <Disclosure
    open={ctl.filter.trim() !== ''}
    id={`group-${g}`}
    data-testid={`group-${g}`}
    class="mb-3 scroll-mt-20 rounded border border-line"
    summaryClass="px-3 py-2 text-meta font-semibold text-fg-2"
  >
    {#snippet summary()}{groupLabel(g)}
      <span class="font-normal text-fg-3">
        {members.length === 1
          ? contextLabel(members[0]!.context)
          : `${members.length} pages`}
      </span>{/snippet}
    {#if help}<p class="px-3 pb-2 text-meta text-fg-3">{help}</p>{/if}
    <table class="w-full max-w-4xl table-fixed text-meta max-md:block">
      <tbody class="max-md:block">
        <tr class="border-t border-line max-md:block">
          <td class="w-2/5 px-3 py-1.5 text-fg-2 max-md:block max-md:w-auto max-md:pb-0">
            {members.length === 1 ? contextLabel(members[0]!.context) : 'Every page'}
          </td>
          <td class="px-3 py-1.5 max-md:block">
            <KeyChips
              {ctl}
              keys={canonical}
              label={groupLabel(g)}
              capturing={ctl.capturingGroupId === g}
              onremove={(k) => ctl.removeGroupKey(g, k)}
              onstart={() => ctl.startCaptureGroup(g)}
            />
          </td>
        </tr>
      </tbody>
    </table>
    {#if members.length > 1}
      <Disclosure
        class="border-t border-line"
        summaryClass="px-3 py-1.5 text-meta text-fg-3"
      >
        {#snippet summary()}Customize per page{/snippet}
        <table class="w-full max-w-4xl table-fixed text-meta max-md:block">
          <tbody class="max-md:block">
            {#each members as action (action.id)}
              {@const field = `overrides.${action.id}`}
              {@const fieldIssues = ctl.issuesForField(field)}
              {@const detached = ctl.memberDetached(action.id)}
              <tr
                class="border-t border-line max-md:block"
                data-testid={`member-${action.id}`}
              >
                <td
                  class="w-2/5 px-3 py-1.5 text-fg-2 max-md:block max-md:w-auto max-md:pb-0"
                >
                  {contextLabel(action.context)}
                  {#if detached}
                    <span
                      class="ml-1 text-warn-text"
                      data-testid={`detached-${action.id}`}
                    >
                      differs from the group
                    </span>
                  {/if}
                  {#if !help && action.description}
                    <div class="text-fg-3">{action.description}</div>
                  {/if}
                  {#if fieldIssues.errors.length > 0}
                    <div class="text-danger-text">{fieldIssues.errors.join('; ')}</div>
                  {/if}
                  {#if fieldIssues.warnings.length > 0}
                    <div class="text-warn-text">{fieldIssues.warnings.join('; ')}</div>
                  {/if}
                </td>
                <td class="px-3 py-1.5 max-md:block">
                  <KeyChips
                    {ctl}
                    keys={ctl.keysOf(action.id)}
                    label={action.label}
                    capturing={ctl.capturingActionId === action.id}
                    onremove={(k) => ctl.removeKey(action.id, k)}
                    onstart={() => ctl.startCapture(action.id)}
                  >
                    {#snippet extra()}
                      {#if detached}
                        <button
                          class="text-warn-text underline hover:text-warn-text"
                          onclick={() => ctl.resetMemberToGroup(action.id)}
                        >
                          reset to group
                        </button>
                      {/if}
                    {/snippet}
                  </KeyChips>
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      </Disclosure>
    {/if}
  </Disclosure>
{/each}
