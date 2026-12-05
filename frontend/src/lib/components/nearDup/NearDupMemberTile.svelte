<!--
  One member of a duplicate group as a tile to compare: the picture large, the served facts that
  decide a keep (size on screen, file size, date, format, edit marker), the plain similarity to the
  representative and, when the group can be resolved, a radio to choose the photo to keep. The tile
  draws what the wire serves; it ranks and measures nothing.
-->
<script lang="ts">
  import { resolve } from '$app/paths';
  import Chip from '$components/ui/Chip.svelte';
  import Button from '$components/ui/Button.svelte';
  import NearDupThumb from '$lib/components/nearDup/NearDupThumb.svelte';
  import SimilarityMeter from '$lib/components/nearDup/SimilarityMeter.svelte';
  import { formatBytes } from '$lib/format/bytes';
  import { formatLocalTime } from '$lib/library/metadataFormat';
  import type { NearDupMemberView } from '$contracts/ts/curationWire';

  let {
    member,
    label,
    suggested = false,
    reasons = [],
    openHref,
    keep,
    busy = false,
    ondecide,
    onundo,
  }: {
    member: NearDupMemberView;
    /** What the picture is called to a screen reader. */
    label: string;
    /** The served best photo of the group. */
    suggested?: boolean;
    /** The served sentences for why it ranks where it does. */
    reasons?: string[];
    /** An app path that opens the photo large; absent where there is no viewer. */
    openHref?: string;
    /** Present when the group can be resolved: the radio's group name and choice. */
    keep?: { name: string; chosen: boolean; onchoose: () => void };
    busy?: boolean;
    ondecide: (kind: 'same' | 'different') => void;
    onundo: (decisionId: string) => void;
  } = $props();

  const photo = $derived(member.photo);
  const pin = $derived(member.decision);
</script>

<li
  class="flex flex-col gap-2 rounded-card border bg-surface-1 p-3 {keep?.chosen
    ? 'border-accent-line'
    : 'border-line'}"
  data-testid="near-dup-member"
  data-suggested={suggested || undefined}
  data-chosen={keep?.chosen || undefined}
>
  <div class="relative">
    {#if openHref}
      <a
        href={resolve(openHref as '/')}
        class="block rounded-card"
        aria-label="Open {label} large"
        title="Open this photo large; Back returns to the group"
        data-testid="near-dup-open"
      >
        <NearDupThumb url={member.thumbnail_url} {label} size="fill" />
      </a>
    {:else}
      <NearDupThumb url={member.thumbnail_url} {label} size="fill" />
    {/if}
  </div>

  <div class="flex min-h-6 flex-wrap items-center gap-1.5" data-testid="near-dup-chips">
    {#if suggested}<Chip tone="accent" icon="circle-check">Suggested keep</Chip>{/if}
    {#if member.is_representative}<Chip>Representative</Chip>{/if}
    {#if photo?.edited}<Chip tone="info">Edited</Chip>{/if}
    {#if member.in_holdout}<Chip tone="holdout">In test holdout</Chip>{/if}
    {#if member.class_name}<Chip>{member.class_name}</Chip>{/if}
  </div>

  {#if member.similarity}
    <SimilarityMeter similarity={member.similarity} cosine={member.cosine_to_rep} />
  {/if}

  {#if photo}
    <p class="break-all text-meta text-fg-1" data-testid="near-dup-file-name">
      {photo.file_name}
    </p>
    <dl
      class="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-meta text-fg-2"
      data-testid="near-dup-facts"
    >
      <dt>Size</dt>
      <dd class="text-fg-1 tabular-nums">
        {photo.width.toLocaleString()} × {photo.height.toLocaleString()}
      </dd>
      <dt>File</dt>
      <dd class="text-fg-1 tabular-nums">{formatBytes(photo.size_bytes)}</dd>
      <dt>Taken</dt>
      <dd class="text-fg-1">
        {photo.taken_local ? formatLocalTime(photo.taken_local) : '—'}
      </dd>
      <dt>Format</dt>
      <dd class="text-fg-1">{photo.file_format || '—'}</dd>
    </dl>
  {:else}
    <code class="break-all text-meta text-fg-1">{member.member_id}</code>
  {/if}

  {#if reasons.length > 0}
    <ul class="list-inside list-disc text-meta text-fg-2" data-testid="near-dup-reasons">
      {#each reasons as reason (reason)}<li>{reason}</li>{/each}
    </ul>
  {/if}

  {#if keep}
    <label
      class="mt-auto flex min-h-8 cursor-pointer items-center gap-2 text-body text-fg-1 touch:min-h-11"
    >
      <input
        type="radio"
        name={keep.name}
        checked={keep.chosen}
        onchange={keep.onchoose}
        data-testid="near-dup-keep-radio"
      />
      Keep this photo
    </label>
  {/if}

  {#if !member.is_representative}
    <div class="flex flex-wrap gap-2">
      {#if pin}
        <Button
          size="sm"
          disabled={busy}
          data-testid="near-dup-undo"
          onclick={() => onundo(pin.id)}
        >
          {pin.kind === 'different' ? 'Undo "not a duplicate"' : 'Undo "keep together"'}
        </Button>
      {:else}
        <Button
          size="sm"
          disabled={busy}
          data-testid="near-dup-different"
          onclick={() => ondecide('different')}
        >
          Not a duplicate
        </Button>
        <Button
          size="sm"
          disabled={busy}
          data-testid="near-dup-same"
          onclick={() => ondecide('same')}
        >
          Keep together
        </Button>
      {/if}
    </div>
  {/if}
</li>
