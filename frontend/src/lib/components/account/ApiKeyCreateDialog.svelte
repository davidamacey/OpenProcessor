<script lang="ts">
  /**
   * Make a key: a name, the permissions (the scopes the server offers this person, with their
   * words), an optional single library, and an optional last day. Nothing here decides which
   * scopes or libraries exist.
   */
  import Modal from '$components/Modal.svelte';
  import Button from '$components/ui/Button.svelte';
  import type { ApiKeyCreate, ApiKeyPage } from '$lib/api_account';

  interface Props {
    options: Pick<ApiKeyPage, 'scope_options' | 'library_options'>;
    busy: boolean;
    onsubmit: (body: ApiKeyCreate) => void;
    oncancel: () => void;
  }
  let { options, busy, onsubmit, oncancel }: Props = $props();

  let name = $state('');
  let scopes = $state<string[]>([]);
  let library = $state('');
  let expires = $state('');
  const id = $props.id();
  const today = new Date().toISOString().slice(0, 10);

  function submit(e: SubmitEvent): void {
    e.preventDefault();
    onsubmit({
      name: name.trim(),
      scopes,
      project_id: library || null,
      // The last day counts to its end, in the person's own time.
      expires_at: expires ? new Date(`${expires}T23:59:59`).toISOString() : null,
    });
  }
</script>

<Modal label="Create an API key" onclose={oncancel}>
  <form class="space-y-4" onsubmit={submit} data-testid="api-key-form">
    <h2 class="text-title font-semibold text-fg-1">Create an API key</h2>
    <div>
      <label class="mb-1 block text-control text-fg-1" for="key-name-{id}">Name</label>
      <input
        id="key-name-{id}"
        class="input w-full"
        type="text"
        maxlength="100"
        required
        aria-describedby="key-name-help-{id}"
        bind:value={name}
        data-testid="api-key-name"
      />
      <p id="key-name-help-{id}" class="mt-1 text-meta text-fg-2">
        What the key is for, so you can tell your keys apart.
      </p>
    </div>
    <fieldset>
      <legend class="mb-1 text-control text-fg-1">Permissions</legend>
      <div class="space-y-2">
        {#each options.scope_options as scope (scope.scope)}
          <label class="flex items-start gap-2 text-body text-fg-1">
            <input
              type="checkbox"
              class="mt-1"
              value={scope.scope}
              bind:group={scopes}
              data-testid="api-key-scope-{scope.scope}"
            />
            <span>
              {scope.label}
              <span class="block text-meta text-fg-2">{scope.help}</span>
            </span>
          </label>
        {/each}
      </div>
    </fieldset>
    {#if options.library_options.length}
      <div>
        <label class="mb-1 block text-control text-fg-1" for="key-library-{id}">
          Library
        </label>
        <select
          id="key-library-{id}"
          class="select w-full"
          aria-describedby="key-library-help-{id}"
          bind:value={library}
          data-testid="api-key-library"
        >
          <option value="">All my libraries</option>
          {#each options.library_options as lib (lib.value)}
            <option value={lib.value}>{lib.label}</option>
          {/each}
        </select>
        <p id="key-library-help-{id}" class="mt-1 text-meta text-fg-2">
          A key limited to one library cannot reach the others.
        </p>
      </div>
    {/if}
    <div>
      <label class="mb-1 block text-control text-fg-1" for="key-expires-{id}">
        Last day
      </label>
      <input
        id="key-expires-{id}"
        class="input w-full"
        type="date"
        min={today}
        aria-describedby="key-expires-help-{id}"
        bind:value={expires}
        data-testid="api-key-expires"
      />
      <p id="key-expires-help-{id}" class="mt-1 text-meta text-fg-2">
        Leave empty for a key that does not expire.
      </p>
    </div>
    <div class="flex justify-end gap-2">
      <Button onclick={oncancel}>Cancel</Button>
      <Button
        type="submit"
        variant="primary"
        loading={busy}
        disabled={!name.trim() || scopes.length === 0}
        disabledReason={name.trim()
          ? 'Choose at least one permission'
          : 'Give the key a name'}
        data-testid="api-key-create"
      >
        Create key
      </Button>
    </div>
  </form>
</Modal>
