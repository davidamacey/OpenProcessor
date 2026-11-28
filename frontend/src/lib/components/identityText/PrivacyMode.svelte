<script lang="ts">
  /**
   * The privacy mode of text on an object: the modes the server offers (never one it does not), the
   * deployment ceiling, what is in effect, and how long a stored reading is kept. A save writes
   * against the revision on screen; a refusal shows the server's sentence.
   */
  import { onMount } from 'svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import Section from '$components/ui/Section.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import SaveBar from '$components/ui/SaveBar.svelte';
  import { createPolicyController } from '$lib/identityText/policyController.svelte';
  import { identityTextWords as words } from '$lib/identityText/wordsStore.svelte';
  import { toastStore } from '$stores/toast.svelte';

  const policy = createPolicyController();
  onMount(() => {
    void policy.load();
    void words.ensure();
    return () => policy.dispose();
  });

  const served = $derived(policy.policy);
  const options = $derived(
    served
      ? served.modes_offered.map((m) => {
          const aboveCeiling =
            served.modes_offered.indexOf(m) >
            served.modes_offered.indexOf(served.ceiling);
          return {
            value: m,
            label: words.mode(m).label,
            disabled: aboveCeiling,
            title: aboveCeiling
              ? `This installation allows at most: ${words.mode(served.ceiling).label}`
              : undefined,
          };
        })
      : [],
  );
  const storing = $derived(policy.mode === 'raw');

  async function save(): Promise<void> {
    if (await policy.save())
      toastStore.success(
        `Text on objects is now: ${words.mode(policy.policy?.effective_mode ?? policy.mode).label}`,
      );
  }
</script>

{#if policy.error}
  <ErrorState
    title="The privacy setting did not load"
    message={policy.error}
    onretry={() => void policy.load()}
  />
{:else if words.error}
  <ErrorState
    title="The words did not load"
    message={words.error}
    onretry={() => void words.ensure()}
  />
{:else if !served || !words.ready}
  <div data-testid="privacy-loading"><Skeleton block class="h-40" /></div>
{:else}
  <Section
    title="Reading and keeping text"
    description="Choose whether the text on your objects is read and kept. Text that is already stored stays until whoever runs this installation removes it."
  >
    <div class="flex flex-col gap-3" data-testid="privacy-mode">
      <Segmented
        label="Text on objects"
        {options}
        value={policy.mode}
        onchange={(m) => (policy.mode = m)}
      />
      <p class="text-meta text-fg-2" data-testid="privacy-mode-help">
        {words.mode(policy.mode).help}
      </p>
      <dl class="flex flex-col gap-2 text-body text-fg-2">
        <div class="flex flex-wrap items-center gap-2">
          <dt>In effect now</dt>
          <dd>
            <Chip tone={served.effective_mode === 'off' ? 'neutral' : 'accent'}>
              <span data-testid="privacy-effective"
                >{words.mode(served.effective_mode).label}</span
              >
            </Chip>
          </dd>
        </div>
        <div class="flex flex-wrap items-center gap-2">
          <dt>This installation allows at most</dt>
          <dd>
            <Chip
              ><span data-testid="privacy-ceiling"
                >{words.mode(served.ceiling).label}</span
              ></Chip
            >
          </dd>
        </div>
      </dl>
      {#if storing}
        <label class="flex max-w-xs flex-col gap-1 text-meta text-fg-2"
          >Keep stored text for (days)
          <input
            class="input tabular-nums"
            type="number"
            min="1"
            inputmode="numeric"
            data-testid="privacy-retention"
            bind:value={policy.retention}
          />
          <span class="text-fg-3">Leave empty to keep it until it is removed.</span>
        </label>
      {/if}
      {#if policy.saveError}
        <div
          class="flex flex-wrap items-center gap-2"
          role="alert"
          data-testid="privacy-error"
        >
          <p class="text-body text-danger-text">{policy.saveError}</p>
          {#if policy.conflict}
            <Button size="sm" icon="refresh-cw" onclick={() => void policy.load()}
              >Reload the setting</Button
            >
          {/if}
        </div>
      {/if}
    </div>
  </Section>
  <SaveBar
    dirty={policy.dirty}
    saving={policy.saving}
    onsave={() => void save()}
    ondiscard={() => policy.discard()}
    message="The privacy setting has unsaved changes."
  />
{/if}
