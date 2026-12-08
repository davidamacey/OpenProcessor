<script lang="ts">
  /**
   * What a box's panel says about a reading that a vote over the frames of one object decided: the
   * confidence tier, how many frames agree, and the vote's id behind an info button (UX rule 3.2).
   * Nothing is drawn for a box without a tier or frames, which is every box while text is off.
   */
  import { onMount } from 'svelte';
  import CopyId from '$components/ui/CopyId.svelte';
  import { identityTextWords as words } from '$lib/identityText/wordsStore.svelte';
  import type { SlotBox } from '$lib/annotations/types';

  let { box }: { box: SlotBox } = $props();
  onMount(() => void words.ensure());

  const frames = $derived(
    box.textFrames != null && box.textFramesAgree != null
      ? {
          agree: box.textFramesAgree,
          of: box.textFrames,
          verb: box.textFramesAgree === 1 ? 'agrees' : 'agree',
          noun: box.textFrames === 1 ? 'frame' : 'frames',
        }
      : null,
  );
</script>

{#if box.textTier || frames}
  <div
    class="flex flex-wrap items-center gap-x-2 text-caption text-fg-2"
    data-testid="identity-text-reading"
  >
    {#if box.textTier}
      <span>
        Reading confidence: <span class="text-fg-1">
          {words.tier(box.textTier).label}
        </span>
      </span>
    {/if}
    {#if frames}
      <span class="tabular-nums">
        {frames.agree} of {frames.of}
        {frames.noun}
        {frames.verb}
      </span>
    {/if}
    {#if box.textVoteId}
      <CopyId what="Vote id" value={box.textVoteId} />
    {/if}
  </div>
{/if}
