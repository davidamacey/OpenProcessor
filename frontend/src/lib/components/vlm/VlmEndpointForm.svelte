<script lang="ts">
  /**
   * The endpoint form, rendered from the served schema (§7.8.5): one
   * `ProfileFieldEditor` per row through the `vlmFieldAsProfileField`
   * adapter, grouped by the served `groups[]`, the advanced rows behind a
   * toggle. `api_key_ref` is a picker over the served `secret_refs` (its
   * `empty_choice` first) with whether the host has that secret beside it;
   * there is no key input anywhere (the row's served help names the host
   * command). `catalog_id` is a picker over the served catalog. Issues are
   * the server's, placed on the row that owns them.
   */
  import ConfigIssueList from '$components/config/ConfigIssueList.svelte';
  import ProfileFieldEditor from '$components/profiles/ProfileFieldEditor.svelte';
  import { issuesForField, unplacedIssues } from '$lib/config/validationIssues';
  import { groupFields } from '$lib/profiles/profileFields';
  import type { ValidationReport } from '$lib/types_config';
  import type { ProfileFieldValue } from '$lib/types_profiles';
  import type {
    VlmCatalogResponse,
    VlmEndpointBody,
    VlmEndpointList,
    VlmEndpointSchema,
  } from '$lib/types_vlm';
  import {
    vlmChoices,
    vlmFieldAsProfileField,
    vlmSchemaAsProfileSchema,
  } from '$lib/vlm/vlmFields';

  interface Props {
    schema: VlmEndpointSchema;
    body: VlmEndpointBody;
    report: ValidationReport | null;
    list: VlmEndpointList | null;
    catalog: VlmCatalogResponse | null;
    readonly?: boolean;
    /** The API key in words (served `api_key_label`), shown in the read-only view. */
    apiKeyLabel?: string;
    onchange: (field: string, value: ProfileFieldValue) => void;
  }

  let {
    schema,
    body,
    report,
    list,
    catalog,
    readonly = false,
    apiKeyLabel = 'No key',
    onchange,
  }: Props = $props();

  let showAdvanced = $state(false);

  const groups = $derived(groupFields(vlmSchemaAsProfileSchema(schema)));
  const fieldIds = $derived(schema.fields.map((f) => f.field));
  const advancedCount = $derived(schema.fields.filter((f) => f.advanced).length);

  const providerDefaults = $derived(schema.provider_defaults[body.provider]);

  /** A field's value as the person reads it, for the read-only view. */
  function shownValue(
    row: VlmEndpointSchema['fields'][number],
    value: ProfileFieldValue | undefined,
  ): string {
    if (row.field === 'api_key_ref') return apiKeyLabel;
    if (typeof value === 'boolean') return value ? 'Yes' : 'No';
    if (value == null || value === '') return row.empty_choice?.label ?? '—';
    const picked =
      row.enum?.find((o) => o.id === value) ??
      vlmChoices(row, list, catalog)?.find((c) => c.id === value);
    if (picked) return 'label' in picked ? picked.label : String(value);
    return String(value);
  }

  function keyPresent(): boolean | null {
    const ref = body.api_key_ref;
    if (ref == null) return null;
    return list?.secret_refs.find((r) => r.ref === ref)?.present ?? null;
  }
</script>

<div class="flex flex-col gap-4" data-testid="vlm-endpoint-form">
  {#if readonly}
    <p class="text-meta text-fg-2" data-testid="vlm-readonly-note">
      These settings cannot be changed here. Clone the endpoint to get a copy you can
      edit.
    </p>
  {/if}

  {#if advancedCount > 0}
    <label class="flex items-center gap-2 text-meta text-fg-2">
      <input type="checkbox" bind:checked={showAdvanced} data-testid="show-advanced" />
      Show advanced fields ({advancedCount})
    </label>
  {/if}

  <ConfigIssueList issues={unplacedIssues(report, fieldIds)} showField />

  {#each groups as g (g.id)}
    {@const visible = g.fields.filter((f) => showAdvanced || !f.advanced)}
    {#if visible.length > 0}
      <section class="flex flex-col gap-3" data-testid="vlm-group" data-group={g.id}>
        <h2 class="text-body font-semibold text-fg-1">{g.label}</h2>
        {#each visible as f (f.field)}
          {@const row = schema.fields.find((r) => r.field === f.field)!}
          {#if readonly}
            <div class="flex flex-col gap-0.5" data-testid="vlm-readonly-field">
              <dt class="text-meta text-fg-2">{row.label}</dt>
              <dd class="text-body text-fg-1">
                {shownValue(
                  row,
                  body[f.field as keyof VlmEndpointBody] as ProfileFieldValue | undefined,
                )}
              </dd>
            </div>
          {:else}
            <ProfileFieldEditor
              field={vlmFieldAsProfileField(row)}
              value={body[f.field as keyof VlmEndpointBody] as
                ProfileFieldValue | undefined}
              issues={issuesForField(report, f.field)}
              choices={vlmChoices(row, list, catalog)}
              applies={null}
              {readonly}
              onchange={(v) => onchange(f.field, v)}
            />
          {/if}
          {#if f.field === 'provider' && providerDefaults}
            <p class="-mt-2 text-meta text-fg-3" data-testid="vlm-provider-defaults">
              Provider defaults: JSON mode {providerDefaults.json_mode}, temperature
              {providerDefaults.temperature ?? 'none (not sent)'}.
            </p>
          {/if}
          {#if f.field === 'api_key_ref' && body.api_key_ref != null && !readonly}
            <p class="-mt-2 text-meta text-fg-3" data-testid="vlm-key-present">
              {keyPresent() === true
                ? 'The host has this secret.'
                : keyPresent() === false
                  ? 'The host does not have this secret.'
                  : 'Whether the host has this secret is not known.'}
            </p>
          {/if}
        {/each}
        {#if !showAdvanced && visible.length < g.fields.length}
          <p class="text-meta text-fg-3">
            {g.fields.length - visible.length} advanced field{g.fields.length -
              visible.length ===
            1
              ? ''
              : 's'} hidden
          </p>
        {/if}
      </section>
    {/if}
  {/each}
</div>
