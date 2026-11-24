<script lang="ts">
  /**
   * Search by reading: the text to find and how it should match. The search runs on the server
   * (the crops list's `region_text`); the text is kept here only, never in the address or a
   * store, and a new mode off answer clears the results with the page.
   */
  import Button from '$components/ui/Button.svelte';
  import Segmented from '$components/ui/Segmented.svelte';
  import TextPhotos from './TextPhotos.svelte';
  import type { TextPhotoQuery } from '$lib/api_identityText';
  import { matchWords } from '$lib/identityText/words';
  import { TEXT_MATCHES, type TextMatch } from '$lib/types_itemFilter';

  let text = $state('');
  let match = $state<TextMatch>('exact');
  let submitted = $state<TextPhotoQuery | null>(null);
  let sequence = $state(0);

  const options = TEXT_MATCHES.map((m) => ({ value: m, label: matchWords(m).label }));

  function search(): void {
    const wanted = text.trim();
    if (!wanted) return;
    submitted = { text: wanted, match };
    sequence += 1;
  }
</script>

<form
  class="flex flex-col gap-3"
  data-testid="text-search"
  onsubmit={(e) => {
    e.preventDefault();
    search();
  }}
>
  <label class="flex max-w-xl flex-col gap-1 text-meta text-fg-2"
    >Text to find
    <input
      class="input"
      type="search"
      maxlength="200"
      autocomplete="off"
      spellcheck="false"
      data-testid="text-search-input"
      bind:value={text}
    />
    <span class="text-fg-3">{matchWords(match).help}</span>
  </label>
  <div class="flex flex-wrap items-center gap-3">
    <Segmented
      label="How the text matches"
      showLabel
      {options}
      value={match}
      onchange={(m) => (match = m as TextMatch)}
    />
    <Button
      variant="primary"
      type="submit"
      icon="search"
      disabled={!text.trim()}
      data-testid="text-search-submit">Search</Button
    >
  </div>
</form>

<div class="mt-6">
  {#if submitted}
    {#key sequence}
      <TextPhotos query={submitted} />
    {/key}
  {/if}
</div>
