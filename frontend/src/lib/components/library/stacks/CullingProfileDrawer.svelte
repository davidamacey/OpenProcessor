<script lang="ts">
  import { untrack } from 'svelte';
  /**
   * The culling profile in a drawer: the thresholds that decide a suggested reject and the
   * weights that rank a stack's photos, one row each as the server served them, with the
   * schema's own sentence under each. Save writes the profile against its revision; the
   * server's refusal is shown as sent.
   */
  import Button from '$components/ui/Button.svelte';
  import Drawer from '$components/ui/Drawer.svelte';
  import type { CullingProfile } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import {
    profileChanged,
    profileRows,
  } from '$lib/components/library/stacks/profileFields';

  interface Props {
    profile: CullingProfile;
    saving: boolean;
    error: unknown;
    onsave: (draft: Pick<CullingProfile, 'thresholds' | 'weights'>) => Promise<boolean>;
    onclose: () => void;
  }
  let { profile, saving, error, onsave, onclose }: Props = $props();

  let draft = $state(
    untrack(() => ({
      thresholds: { ...profile.thresholds },
      weights: { ...profile.weights },
    })),
  );
  const rows = $derived(profileRows(profile));
  const dirty = $derived(profileChanged(profile, draft));

  function value(group: 'thresholds' | 'weights', key: string): number | boolean {
    return draft[group][key]!;
  }

  function set(group: 'thresholds' | 'weights', key: string, v: number | boolean): void {
    draft = { ...draft, [group]: { ...draft[group], [key]: v } };
  }

  async function save(): Promise<void> {
    if (await onsave(draft)) onclose();
  }
</script>

<Drawer label="Culling settings" side="right" widthClass="w-[28rem]" {onclose}>
  <form
    class="flex flex-col gap-4 p-4"
    data-testid="culling-profile"
    onsubmit={(e) => {
      e.preventDefault();
      void save();
    }}
  >
    {#each ['thresholds', 'weights'] as const as group (group)}
      <fieldset class="flex flex-col gap-3">
        <legend class="mb-1 text-title font-semibold text-fg-1">
          {group === 'thresholds' ? 'Limits' : 'Weights for the top photo'}
        </legend>
        {#each rows.filter((r) => r.group === group) as row (row.key)}
          <div class="flex flex-col gap-1">
            <label class="flex items-center justify-between gap-3 text-body text-fg-1">
              {row.label}
              {#if row.kind === 'switch'}
                <input
                  type="checkbox"
                  checked={value(group, row.key) === true}
                  data-testid="profile-{group}-{row.key}"
                  onchange={(e) => set(group, row.key, e.currentTarget.checked)}
                />
              {:else}
                <input
                  type="number"
                  step="any"
                  class="input w-28 text-right tabular-nums"
                  value={value(group, row.key)}
                  data-testid="profile-{group}-{row.key}"
                  oninput={(e) => {
                    const n = e.currentTarget.valueAsNumber;
                    if (!Number.isNaN(n)) set(group, row.key, n);
                  }}
                />
              {/if}
            </label>
            {#if row.help || row.limits.length > 0}
              <p class="text-meta text-fg-2">
                {[
                  row.help,
                  row.limits.length > 0 ? `Allowed: ${row.limits.join(', ')}.` : '',
                ]
                  .filter(Boolean)
                  .join(' ')}
              </p>
            {/if}
          </div>
        {/each}
      </fieldset>
    {/each}
    {#if error}
      <p class="text-body text-danger-text" role="alert" data-testid="profile-error">
        {apiErrorText(error)}
      </p>
    {/if}
    <div class="flex justify-end gap-2">
      {#if dirty}
        <Button
          disabled={saving}
          onclick={() =>
            (draft = {
              thresholds: { ...profile.thresholds },
              weights: { ...profile.weights },
            })}
        >
          Discard
        </Button>
      {/if}
      <Button
        type="submit"
        variant="primary"
        loading={saving}
        disabled={!dirty}
        title={dirty ? undefined : 'Nothing has changed'}
        data-testid="profile-save"
      >
        Save
      </Button>
    </div>
  </form>
</Drawer>
