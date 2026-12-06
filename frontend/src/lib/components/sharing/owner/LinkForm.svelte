<script lang="ts">
  /**
   * Makes a link to an album. Every choice, default and limit is served (`ShareChoices`): the
   * expiries, what visitors see (a refused choice is off, with its reason), and the upload
   * limits. A custom address is offered only with a password. A refusal (an address already
   * taken, a link that cannot be reached from outside) is shown as the server worded it.
   */
  import Button from '$components/ui/Button.svelte';
  import Icon from '$components/ui/Icon.svelte';
  import type { ShareChoices, ShareLinkCreated } from '$contracts/ts/libraryWire';
  import { apiErrorText } from '$lib/api_errors';
  import { createLink } from '$lib/api_sharing';
  import DetailsPicker from './DetailsPicker.svelte';
  import PlateTextSwitch from './PlateTextSwitch.svelte';

  interface Props {
    choices: ShareChoices;
    albumId: string;
    oncreated: (created: ShareLinkCreated) => void;
    oncancel: () => void;
  }
  let { choices, albumId, oncreated, oncancel }: Props = $props();

  const GIB = 1024 ** 3;
  const limits = $derived(choices.limits);

  /* The form starts from the served defaults, once. */
  /* svelte-ignore state_referenced_locally */
  let days = $state(
    choices.expiries.find((e) => e.default)?.days ?? choices.expiries[0]?.days ?? 30,
  );
  /* svelte-ignore state_referenced_locally */
  let details = $state(
    choices.details.find((d) => d.default && d.allowed)?.value ??
      choices.details.find((d) => d.allowed)?.value ??
      '',
  );
  let title = $state('');
  let password = $state('');
  let showPassword = $state(false);
  let slug = $state('');
  let allowDownload = $state(true);
  let includePlateText = $state(false);
  let allowUpload = $state(false);
  /* svelte-ignore state_referenced_locally */
  let maxFiles = $state(choices.limits.upload_files_default);
  /* svelte-ignore state_referenced_locally */
  let maxGib = $state(choices.limits.upload_bytes_default / GIB);
  let busy = $state(false);
  let error = $state<string | null>(null);

  const canMake = $derived(
    choices.public_url_state !== 'missing' && details !== '' && !busy,
  );

  async function submit(e: SubmitEvent): Promise<void> {
    e.preventDefault();
    if (!canMake) return;
    busy = true;
    error = null;
    try {
      const created = await createLink({
        target: 'album',
        album_id: albumId,
        image_ids: null,
        title: title.trim() === '' ? null : title.trim(),
        password: password === '' ? null : password,
        slug: password !== '' && slug.trim() !== '' ? slug.trim() : null,
        expires_in_days: days,
        details,
        allow_download: allowDownload,
        include_plate_text: includePlateText,
        allow_upload: allowUpload,
        upload_max_files: allowUpload ? maxFiles : null,
        upload_max_bytes: allowUpload ? Math.round(maxGib * GIB) : null,
      });
      oncreated(created);
    } catch (err) {
      error = apiErrorText(err);
    } finally {
      busy = false;
    }
  }
</script>

<form class="flex flex-col gap-4" onsubmit={submit} data-testid="link-form">
  {#if choices.public_url_sentence}
    <p
      class="flex items-start gap-2 rounded-control border border-line bg-surface-2 p-3 text-meta text-fg-1"
      role={choices.public_url_state === 'missing' ? 'alert' : undefined}
      data-testid="link-public-url"
    >
      <Icon name="info" size={16} class="mt-0.5 shrink-0 text-fg-3" />
      {choices.public_url_sentence}
    </p>
  {/if}

  <label class="block text-body">
    <span class="mb-1 block text-meta text-fg-2">Name</span>
    <input
      class="input w-full"
      type="text"
      bind:value={title}
      maxlength="200"
      data-testid="link-title"
    />
    <span class="mt-1 block text-caption text-fg-3">
      Optional. Visitors see it above the photos.
    </span>
  </label>

  <label class="block text-body">
    <span class="mb-1 block text-meta text-fg-2">Stops working after</span>
    <select class="select w-full" bind:value={days} data-testid="link-expiry">
      {#each choices.expiries as e (e.days)}
        <option value={e.days}>{e.label}</option>
      {/each}
    </select>
  </label>

  <div class="block text-body">
    <label for="link-password" class="mb-1 block text-meta text-fg-2">Password</label>
    <div class="flex gap-2">
      <input
        id="link-password"
        class="input min-w-0 flex-1"
        type={showPassword ? 'text' : 'password'}
        bind:value={password}
        autocomplete="new-password"
        data-testid="link-password"
      />
      <Button
        icon={showPassword ? 'eye-off' : 'eye'}
        aria-label={showPassword ? 'Hide the password' : 'Show the password'}
        aria-pressed={showPassword}
        data-testid="link-password-toggle"
        onclick={() => (showPassword = !showPassword)}
      />
    </div>
    <span class="mt-1 block text-caption text-fg-3">
      Optional. Visitors are asked for it before they see anything.
    </span>
  </div>

  {#if password !== ''}
    <label class="block text-body">
      <span class="mb-1 block text-meta text-fg-2">Custom address</span>
      <input
        class="input w-full"
        type="text"
        bind:value={slug}
        minlength={limits.slug_min}
        maxlength={limits.slug_max}
        autocapitalize="none"
        spellcheck="false"
        data-testid="link-slug"
      />
      <span class="mt-1 block text-caption text-fg-3">
        Optional. Lower-case letters, digits and hyphens. Leave it empty for a random
        address.
      </span>
    </label>
  {/if}

  <DetailsPicker
    choices={choices.details}
    value={details}
    onchange={(v) => (details = v)}
  />

  <label class="flex items-start gap-3 text-body text-fg-1 touch:min-h-11">
    <input
      type="checkbox"
      class="mt-1"
      bind:checked={allowDownload}
      data-testid="link-download"
    />
    <span>
      Visitors can download
      <span class="block text-meta text-fg-2">
        They can save single photos and ask for the whole album as a zip.
      </span>
    </span>
  </label>

  <PlateTextSwitch
    checked={includePlateText}
    testid="link-plate-text"
    onchange={(on) => (includePlateText = on)}
  />

  <div class="flex flex-col gap-3">
    <label class="flex items-start gap-3 text-body text-fg-1 touch:min-h-11">
      <input
        type="checkbox"
        class="mt-1"
        bind:checked={allowUpload}
        data-testid="link-upload"
      />
      <span>
        Visitors can add photos
        <span class="block text-meta text-fg-2">
          Photos they add go into this album. You can remove them later.
        </span>
      </span>
    </label>
    {#if allowUpload}
      <div class="grid grid-cols-2 gap-3 pl-7">
        <label class="block text-body">
          <span class="mb-1 block text-meta text-fg-2">Most photos</span>
          <input
            class="input w-full tabular-nums"
            type="number"
            min="1"
            max={limits.upload_files_max}
            bind:value={maxFiles}
            data-testid="link-max-files"
          />
        </label>
        <label class="block text-body">
          <span class="mb-1 block text-meta text-fg-2">Most data, in GB</span>
          <input
            class="input w-full tabular-nums"
            type="number"
            min="0.1"
            step="0.1"
            max={limits.upload_bytes_max / GIB}
            bind:value={maxGib}
            data-testid="link-max-gb"
          />
        </label>
      </div>
    {/if}
  </div>

  {#if error}
    <p class="text-body text-danger-text" role="alert" data-testid="link-error">
      {error}
    </p>
  {/if}
  <div class="flex flex-wrap justify-end gap-2">
    <Button class="touch:min-h-11" disabled={busy} onclick={oncancel}>Cancel</Button>
    <Button
      type="submit"
      variant="primary"
      icon="link"
      class="touch:min-h-11"
      loading={busy}
      disabled={!canMake}
      disabledReason={choices.public_url_state === 'missing'
        ? (choices.public_url_sentence ?? undefined)
        : undefined}
      data-testid="link-make"
    >
      Make the link
    </Button>
  </div>
</form>
