<script lang="ts">
  /**
   * Server settings (administrator): how people sign in, the mail account, what phones may send,
   * how videos are prepared and how many exports a project keeps. Every value, option list, bound
   * and sentence is served by `GET /curation/admin/settings`; this page draws them. A save sends
   * the sections that changed with the revision it read; a stale one shows the server's message
   * and loads the current values.
   */
  import { onMount } from 'svelte';
  import { StepUpCancelled, stepUp } from '$components/account/stepUp.svelte';
  import Card from '$components/ui/Card.svelte';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import PageHeader from '$components/ui/PageHeader.svelte';
  import SaveBar from '$components/ui/SaveBar.svelte';
  import Section from '$components/ui/Section.svelte';
  import Skeleton from '$components/ui/Skeleton.svelte';
  import { getServerSettings, patchServerSettings } from '$lib/api_admin_settings';
  import { apiErrorText } from '$lib/api_errors';
  import {
    buildPatch,
    defaultPort,
    dirtySections,
    isStale,
    sectionsOf,
    toDraft,
    wordsOf,
    type Draft,
  } from '$lib/settings/serverSettings';
  import type { ServerSettingsAnswer } from '$lib/types_admin_settings';
  import { toastStore } from '$stores/toast.svelte';

  let answer = $state<ServerSettingsAnswer | null>(null);
  let draft = $state<Draft | null>(null);
  let loadError = $state<unknown>(null);
  let saving = $state(false);
  let refusal = $state('');

  function adopt(a: ServerSettingsAnswer): void {
    answer = a;
    draft = toDraft(a);
  }

  async function load(): Promise<void> {
    loadError = null;
    try {
      adopt(await getServerSettings());
    } catch (e) {
      loadError = e;
    }
  }
  onMount(() => void load());

  const dirty = $derived(answer && draft ? dirtySections(answer, draft) : []);
  const titleOf = (key: string) =>
    answer?.sections.find((s) => s.key === key)?.title ?? key;

  async function save(): Promise<void> {
    if (!answer || !draft) return;
    const patch = buildPatch(answer, draft);
    saving = true;
    refusal = '';
    try {
      adopt(await stepUp.run(() => patchServerSettings(patch)));
      toastStore.success('Server settings saved.');
    } catch (e) {
      if (e instanceof StepUpCancelled) return;
      refusal = apiErrorText(e);
      if (isStale(e)) await load();
    } finally {
      saving = false;
    }
  }
</script>

<div>
  <PageHeader
    title="Server settings"
    description="How this server signs people in, sends email and handles phones, videos and exports."
  />
  {#if loadError}
    <ErrorState
      title="The settings did not load"
      error={loadError}
      onretry={() => void load()}
    />
  {:else if !answer || !draft}
    <div data-testid="server-settings-loading"><Skeleton lines={8} /></div>
  {:else}
    <div data-testid="server-settings">
      {#snippet words(field: string)}
        {@const w = wordsOf(answer!, field)}
        <span class="block text-control text-fg-1">{w.label}</span>
        {#if w.help}<span class="block text-meta text-fg-3">{w.help}</span>{/if}
      {/snippet}
      {#snippet toggle(
        field: string,
        name: string,
        checked: boolean,
        set: (v: boolean) => void,
      )}
        <label class="flex items-start gap-3" data-testid={`field-${field}`}>
          <input
            type="checkbox"
            class="mt-1"
            {checked}
            onchange={(e) => set((e.currentTarget as HTMLInputElement).checked)}
            aria-label={wordsOf(answer!, field).label}
            {name}
          />
          <span>{@render words(field)}</span>
        </label>
      {/snippet}
      {#snippet entry(field: string, id: string, input: import('svelte').Snippet)}
        <div data-testid={`field-${field}`}>
          <label class="mb-1 block" for={id}>{@render words(field)}</label>
          {@render input()}
        </div>
      {/snippet}

      {#each sectionsOf(answer) as sec (sec.key)}
        <Section title={sec.title} description={sec.help}>
          <Card>
            <div class="grid gap-4 md:grid-cols-2" data-testid={`section-${sec.key}`}>
              {#if sec.key === 'sign_in'}
                {@render toggle(
                  'sign_in.password_sign_in',
                  'password_sign_in',
                  draft!.sign_in.password_sign_in,
                  (v) => (draft!.sign_in.password_sign_in = v),
                )}
                {#snippet minLen()}
                  <input
                    id="ss-min-length"
                    class="input w-32"
                    type="number"
                    min={answer!.options.password_min_length.minimum ?? undefined}
                    max={answer!.options.password_min_length.maximum ?? undefined}
                    bind:value={draft!.sign_in.password_min_length}
                  />
                {/snippet}
                {@render entry('sign_in.password_min_length', 'ss-min-length', minLen)}
                {#snippet issuer()}
                  <input
                    id="ss-issuer"
                    class="input w-full"
                    type="url"
                    bind:value={draft!.sign_in.oidc_issuer}
                  />
                {/snippet}
                {@render entry('sign_in.oidc_issuer', 'ss-issuer', issuer)}
                {#snippet clientId()}
                  <input
                    id="ss-client"
                    class="input w-full"
                    bind:value={draft!.sign_in.oidc_client_id}
                  />
                {/snippet}
                {@render entry('sign_in.oidc_client_id', 'ss-client', clientId)}
                {#snippet scopes()}
                  <input
                    id="ss-scopes"
                    class="input w-full"
                    placeholder={answer!.options.oidc_default_scopes.join(' ')}
                    bind:value={draft!.sign_in.oidc_scopes}
                  />
                {/snippet}
                {@render entry('sign_in.oidc_scopes', 'ss-scopes', scopes)}
                {#snippet roleClaim()}
                  <input
                    id="ss-role"
                    class="input w-full"
                    bind:value={draft!.sign_in.oidc_role_claim}
                  />
                {/snippet}
                {@render entry('sign_in.oidc_role_claim', 'ss-role', roleClaim)}
                {#snippet quotaClaim()}
                  <input
                    id="ss-quota"
                    class="input w-full"
                    bind:value={draft!.sign_in.oidc_quota_claim}
                  />
                {/snippet}
                {@render entry('sign_in.oidc_quota_claim', 'ss-quota', quotaClaim)}
                {#snippet adminGroup()}
                  <input
                    id="ss-group"
                    class="input w-full"
                    bind:value={draft!.sign_in.oidc_admin_group}
                  />
                {/snippet}
                {@render entry('sign_in.oidc_admin_group', 'ss-group', adminGroup)}
                {#snippet buttonText()}
                  <input
                    id="ss-button"
                    class="input w-full"
                    bind:value={draft!.sign_in.oidc_button_text}
                  />
                {/snippet}
                {@render entry('sign_in.oidc_button_text', 'ss-button', buttonText)}
                {@render toggle(
                  'sign_in.oidc_allow_http',
                  'oidc_allow_http',
                  draft!.sign_in.oidc_allow_http,
                  (v) => (draft!.sign_in.oidc_allow_http = v),
                )}
                {@render toggle(
                  'sign_in.oidc_auto_create',
                  'oidc_auto_create',
                  draft!.sign_in.oidc_auto_create,
                  (v) => (draft!.sign_in.oidc_auto_create = v),
                )}
              {:else if sec.key === 'email'}
                {#snippet host()}
                  <input
                    id="ss-host"
                    class="input w-full"
                    bind:value={draft!.email.host}
                  />
                {/snippet}
                {@render entry('email.host', 'ss-host', host)}
                {#snippet port()}
                  <input
                    id="ss-port"
                    class="input w-32"
                    inputmode="numeric"
                    placeholder={String(
                      defaultPort(answer!, draft!.email.security) ?? '',
                    )}
                    bind:value={draft!.email.port}
                  />
                {/snippet}
                {@render entry('email.port', 'ss-port', port)}
                {#snippet security()}
                  <select
                    id="ss-security"
                    class="input w-full"
                    bind:value={draft!.email.security}
                  >
                    {#each answer!.options.smtp_security as o (o.value)}
                      <option value={o.value}>{o.label}</option>
                    {/each}
                  </select>
                {/snippet}
                {@render entry('email.security', 'ss-security', security)}
                {#snippet user()}
                  <input
                    id="ss-user"
                    class="input w-full"
                    bind:value={draft!.email.username}
                  />
                {/snippet}
                {@render entry('email.username', 'ss-user', user)}
                {#snippet sender()}
                  <input
                    id="ss-sender"
                    class="input w-full"
                    bind:value={draft!.email.sender}
                  />
                {/snippet}
                {@render entry('email.sender', 'ss-sender', sender)}
              {:else if sec.key === 'phones'}
                {@render toggle(
                  'phones.hints',
                  'hints',
                  draft.phones.hints,
                  (v) => (draft!.phones.hints = v),
                )}
                {@render toggle(
                  'phones.title_drafts',
                  'title_drafts',
                  draft.phones.title_drafts,
                  (v) => (draft!.phones.title_drafts = v),
                )}
              {:else if sec.key === 'videos'}
                {#snippet transcode()}
                  <select
                    id="ss-transcode"
                    class="input w-full"
                    bind:value={draft!.videos.transcode}
                  >
                    {#each answer!.options.media_transcode as o (o.value)}
                      <option value={o.value}>{o.label}</option>
                    {/each}
                  </select>
                {/snippet}
                {@render entry('videos.transcode', 'ss-transcode', transcode)}
              {:else if sec.key === 'exports'}
                {#snippet keepLast()}
                  <input
                    id="ss-keep"
                    class="input w-32"
                    type="number"
                    min={answer!.options.export_keep_last.minimum ?? undefined}
                    bind:value={draft!.exports.keep_last}
                  />
                {/snippet}
                {@render entry('exports.keep_last', 'ss-keep', keepLast)}
              {/if}
            </div>
          </Card>
        </Section>
      {/each}

      {#if refusal}
        <p
          class="mb-2 text-meta text-danger-text"
          role="alert"
          data-testid="server-settings-refusal"
        >
          {refusal}
        </p>
      {/if}
      <SaveBar
        dirty={dirty.length > 0}
        {saving}
        message={dirty.length ? `Changed: ${dirty.map(titleOf).join(', ')}.` : undefined}
        onsave={() => void save()}
        ondiscard={() => {
          draft = toDraft(answer!);
          refusal = '';
        }}
      />
    </div>
  {/if}
</div>
