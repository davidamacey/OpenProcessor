<script lang="ts">
  /**
   * "Plate text", a section of the photo info panel after "Objects found": each plate reading of
   * the photo with how sure the readers are (served words), a mark when a person typed it, and
   * the edits: change the text, "Use this reading" when the readers disagree, "Not a plate", and
   * "Add a plate" for one the detector missed (the viewer then asks for a box).
   * A write answers the photo's readings again; a refusal is shown as the server worded it over
   * a fresh read. While plate reading is off, unavailable or not done for the photo the section
   * says so and holds no reading.
   */
  import ConfirmDialog from '$components/ConfirmDialog.svelte';
  import Button from '$components/ui/Button.svelte';
  import Chip from '$components/ui/Chip.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import type { IdentityTextReading, PhotoDetail } from '$contracts/ts/libraryWire';
  import { humanizeId } from '$lib/humanizeId';
  import { identityTextWords as words } from '$lib/identityText/wordsStore.svelte';
  import {
    isPersonText,
    needsCheck,
    otherReadings,
    platePhase,
  } from '$lib/library/plateView';
  import { mediaNoun } from '$lib/library/mediaKind';
  import { plateReadings } from '$lib/library/plateReadings.svelte';
  import { onMount, untrack } from 'svelte';

  let { photo }: { photo: PhotoDetail } = $props();

  const MAX_CHARS = 16;
  const noun = $derived(mediaNoun(photo));
  const phase = $derived(platePhase(photo.identity_text));
  const mine = $derived(plateReadings.imageId === photo.image_id);
  let editing = $state<string | null>(null);
  let draft = $state('');
  let removing = $state<IdentityTextReading | null>(null);

  onMount(() => void words.ensure());
  // Another photo: an open editor or confirm belongs to the one before.
  $effect(() => {
    void photo.image_id;
    editing = null;
    removing = null;
  });
  // The store's own state is not a dependency: a refused write re-reads the readings, and that
  // must not close the editor the person is typing in.
  $effect(() => {
    const id = photo.image_id;
    if (phase === 'done') untrack(() => void plateReadings.ensure(id));
  });

  const key = (r: IdentityTextReading): string => `${r.vehicle_item}:${r.box_id}`;
  const tone = (tier: string | null): 'success' | 'warn' | 'neutral' =>
    tier === 'confident' ? 'success' : tier === 'partial' ? 'warn' : 'neutral';

  function edit(r: IdentityTextReading): void {
    plateReadings.dismissError();
    editing = key(r);
    draft = r.text;
  }

  async function save(r: IdentityTextReading): Promise<void> {
    if (draft.trim() === '' || draft.trim() === r.text) {
      editing = null;
      return;
    }
    if (await plateReadings.correct(r, draft.trim())) editing = null;
  }

  async function confirmRemove(): Promise<void> {
    const r = removing;
    if (!r) return;
    await plateReadings.reject(r);
    removing = null;
  }
</script>

{#snippet addPlate()}
  <div class="mt-2">
    <Button
      size="sm"
      variant="ghost"
      icon="square-dashed"
      disabled={plateReadings.busy}
      title={words.control('add_plate').help}
      data-testid="plate-add"
      onclick={() => (plateReadings.drawing = true)}
    >
      {words.control('add_plate').label}
    </Button>
  </div>
{/snippet}

<section class="px-4 py-3" aria-labelledby="info-plates" data-testid="info-plates">
  <h2 id="info-plates" class="mb-1 text-body font-semibold text-fg-1">Plate text</h2>

  {#if phase === 'off'}
    <p class="text-body text-fg-3" data-testid="plate-state">{words.offSentence}</p>
  {:else if phase !== 'done'}
    <p class="text-body text-fg-3" data-testid="plate-state" data-state={phase}>
      {words.state(phase, noun).label}
    </p>
    {@render addPlate()}
  {:else if !mine || plateReadings.status === 'loading' || plateReadings.status === 'idle'}
    <Skeleton lines={2} class="w-40" />
  {:else if plateReadings.status === 'failed' || plateReadings.status === 'off'}
    <div class="flex items-center gap-2" role="status">
      <p class="min-w-0 flex-1 text-meta text-warn-text" data-testid="plate-failed">
        {plateReadings.error}
      </p>
      {#if plateReadings.status === 'failed'}
        <Button
          size="sm"
          variant="ghost"
          icon="refresh-cw"
          onclick={() => void plateReadings.ensure(photo.image_id, true)}
        >
          Retry
        </Button>
      {/if}
    </div>
  {:else}
    {#if plateReadings.error}
      <p class="mb-2 text-meta text-danger-text" role="alert" data-testid="plate-error">
        {plateReadings.error}
      </p>
    {/if}
    {#if plateReadings.readings.length === 0}
      <p class="text-body text-fg-3" data-testid="plate-state" data-state="none_found">
        {words.state('none_found', noun).label}
      </p>
      {@render addPlate()}
    {:else}
      <ul class="flex flex-col gap-3" data-testid="plate-readings">
        {#each plateReadings.readings as r (key(r))}
          {@const agreement = words.agreement(r.agreement)}
          <li class="flex flex-col gap-1" data-testid="plate-reading">
            <div class="flex flex-wrap items-center gap-2">
              <code
                class="text-body font-semibold tracking-wide text-fg-1"
                data-testid="plate-text"
              >
                {r.text}
              </code>
              {#if r.tier}
                <Chip tone={tone(r.tier)} title={words.tier(r.tier).help}>
                  {words.tier(r.tier).label}
                </Chip>
              {/if}
              {#if isPersonText(r)}
                <span
                  data-testid="plate-corrected"
                  title={words.control('corrected').help}
                >
                  <Chip tone="accent" icon="check">
                    {words.control('corrected').label}
                  </Chip>
                </span>
              {/if}
            </div>
            {#if !isPersonText(r)}
              <p
                class="text-meta {needsCheck(r) ? 'text-warn-text' : 'text-fg-2'}"
                title={agreement.help}
                data-testid="plate-agreement"
                data-agreement={r.agreement}
              >
                {agreement.label}
              </p>
              {#if r.agreement === 'single' && agreement.help}
                <p class="text-caption text-fg-3">{agreement.help}</p>
              {/if}
            {/if}
            {#if needsCheck(r)}
              <ul class="flex flex-col gap-1" data-testid="plate-offers">
                {#each otherReadings(r) as o (o.reader)}
                  <li class="flex items-center justify-between gap-2">
                    <span class="min-w-0 text-body text-fg-1">
                      <span class="text-meta text-fg-3">{humanizeId(o.reader)}</span>
                      <code class="tracking-wide">{o.text}</code>
                    </span>
                    <Button
                      size="sm"
                      variant="ghost"
                      disabled={plateReadings.busy}
                      data-testid="plate-use-reading"
                      aria-label="{words.control('use_reading').label}: {o.text}"
                      onclick={() => void plateReadings.correct(r, o.text)}
                    >
                      {words.control('use_reading').label}
                    </Button>
                  </li>
                {/each}
              </ul>
            {/if}
            {#if editing === key(r)}
              <form
                class="flex items-center gap-2"
                onsubmit={(e) => {
                  e.preventDefault();
                  void save(r);
                }}
              >
                <input
                  class="input min-w-0 flex-1 font-mono touch:min-h-11"
                  type="text"
                  maxlength={MAX_CHARS}
                  autocomplete="off"
                  autocapitalize="characters"
                  spellcheck="false"
                  aria-label="Plate text"
                  bind:value={draft}
                  onkeydown={(e) => e.key === 'Escape' && (editing = null)}
                  data-testid="plate-edit-input"
                />
                <Button
                  type="submit"
                  size="sm"
                  variant="primary"
                  loading={plateReadings.busy}
                  data-testid="plate-edit-save"
                >
                  Save
                </Button>
                <Button size="sm" variant="ghost" onclick={() => (editing = null)}>
                  Cancel
                </Button>
              </form>
            {:else}
              <div class="flex gap-1">
                <Button
                  size="sm"
                  variant="ghost"
                  icon="pencil"
                  disabled={plateReadings.busy}
                  data-testid="plate-edit"
                  onclick={() => edit(r)}
                >
                  Edit
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  icon="ban"
                  disabled={plateReadings.busy}
                  data-testid="plate-not-a-plate"
                  onclick={() => (removing = r)}
                >
                  {words.control('not_a_plate').label}
                </Button>
              </div>
            {/if}
          </li>
        {/each}
      </ul>
      {@render addPlate()}
    {/if}
  {/if}
</section>

{#if removing}
  <ConfirmDialog
    title={words.control('not_a_plate').label}
    confirmLabel={words.control('not_a_plate').label}
    danger
    busy={plateReadings.busy}
    onconfirm={() => void confirmRemove()}
    oncancel={() => (removing = null)}
  >
    <p class="text-body text-fg-1">
      <code>{removing.text}</code>
      {words.control('not_a_plate').help}
    </p>
  </ConfirmDialog>
{/if}
