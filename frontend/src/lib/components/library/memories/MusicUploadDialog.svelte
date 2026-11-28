<script lang="ts">
  /**
   * Adds a track: the audio file, its licence and its mood. The mood is how a memory picks its
   * track; it can be left out. The server's refusals are shown as sent.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { MusicTrack } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { uploadMusic } from '$lib/api_libraryMemories';
  import { MOOD_WORDS, NO_MOOD } from './memoryWords';

  interface Props {
    onclose: () => void;
    onadded: (track: MusicTrack) => void;
  }
  let { onclose, onadded }: Props = $props();

  let file = $state<File | null>(null);
  let title = $state('');
  let artist = $state('');
  let licence = $state('');
  let licenceUrl = $state('');
  let attribution = $state('');
  let mood = $state('');
  let busy = $state(false);
  let error = $state<string | null>(null);

  const complete = $derived(
    file !== null && [title, artist, licence, licenceUrl].every((v) => v.trim() !== ''),
  );

  function picked(e: Event & { currentTarget: HTMLInputElement }): void {
    file = e.currentTarget.files?.[0] ?? null;
    if (file && title.trim() === '') title = file.name.replace(/\.[^.]+$/, '');
  }

  async function add(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (busy || !complete || !file) return;
    busy = true;
    error = null;
    try {
      onadded(
        await uploadMusic(file, {
          title: title.trim(),
          artist: artist.trim(),
          licence: licence.trim(),
          licence_url: licenceUrl.trim(),
          attribution: attribution.trim() === '' ? null : attribution.trim(),
          mood: mood === '' ? null : mood,
        }),
      );
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<Modal label="Add a track" {onclose} data-testid="track-dialog">
  <h2 class="mb-3 text-title font-semibold text-fg-1">Add a track</h2>
  <form onsubmit={add} class="flex flex-col gap-3">
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Audio file</span>
      <input
        class="input w-full"
        type="file"
        accept="audio/*"
        onchange={picked}
        required
        data-testid="track-file"
      />
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Title</span>
      <input
        class="input w-full"
        type="text"
        bind:value={title}
        maxlength="200"
        required
        data-testid="track-title-input"
      />
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Artist</span>
      <input
        class="input w-full"
        type="text"
        bind:value={artist}
        maxlength="200"
        required
        data-testid="track-artist"
      />
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Licence</span>
      <input
        class="input w-full"
        type="text"
        bind:value={licence}
        maxlength="100"
        required
        data-testid="track-licence"
      />
      <span class="mt-1 block text-caption text-fg-3">
        For example CC0, Public domain or CC BY 4.0.
      </span>
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Licence link</span>
      <input
        class="input w-full"
        type="url"
        bind:value={licenceUrl}
        maxlength="2000"
        required
        data-testid="track-licence-url"
      />
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Credit line</span>
      <input
        class="input w-full"
        type="text"
        bind:value={attribution}
        maxlength="500"
        data-testid="track-attribution"
      />
      <span class="mt-1 block text-caption text-fg-3">
        Optional. Printed on the end card of a video that uses the track.
      </span>
    </label>
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Mood</span>
      <select class="select w-full" bind:value={mood} data-testid="track-mood">
        <option value="">{NO_MOOD}</option>
        {#each Object.entries(MOOD_WORDS) as [value, word] (value)}
          <option {value}>{word}</option>
        {/each}
      </select>
      <span class="mt-1 block text-caption text-fg-3">
        A memory suggests a track with the same mood.
      </span>
    </label>
    {#if error}
      <p class="text-body text-danger-text" role="alert" data-testid="track-error">
        {error}
      </p>
    {/if}
    <div class="mt-1 flex justify-end gap-2">
      <Button class="touch:min-h-11" onclick={onclose}>Cancel</Button>
      <Button
        class="touch:min-h-11"
        type="submit"
        variant="primary"
        loading={busy}
        disabled={!complete}
        title={complete
          ? undefined
          : 'Choose a file and fill in every field but the credit line'}
        data-testid="track-add"
      >
        Add track
      </Button>
    </div>
  </form>
</Modal>
