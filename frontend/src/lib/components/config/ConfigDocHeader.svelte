<script lang="ts">
  import PageHeader from '$components/ui/PageHeader.svelte';
  /** The title row of a config editor page: the name, what is served about the document,
   *  and the way back to the list. */
  import { page } from '$app/state';
  import { resolve } from '$app/paths';
  import type { ConfigEditorView } from '$lib/config/configEditor.svelte';
  import { projectHref } from '$lib/projectPaths';
  import { setCrumbName } from '$stores/crumbName.svelte';

  interface Props {
    name: string;
    /** The served display name; the title falls back to `name` only before the document loads. */
    title?: string;
    doc: ConfigEditorView['doc'];
    /** Project-relative list path, before `resolve`. */
    listPath: Parameters<typeof projectHref>[0];
    listLabel: string;
    /** Also say when the saved revision is not the active one, and where a clone came from. */
    lineage?: boolean;
  }

  let { name, title, doc: d, listPath, listLabel, lineage = false }: Props = $props();

  // The last breadcrumb is the document's name in words, not its id.
  $effect(() => {
    if (title) setCrumbName(page.url.pathname, title);
  });
</script>

<PageHeader title={title ?? name}>
  {#snippet meta()}
    {#if d}
      <span class="text-body text-fg-2" data-testid="config-meta">
        {d.source}{d.revision != null ? ` · revision ${d.revision}` : ''}{d.read_only
          ? ' · read-only'
          : ''}
      </span>
      {#if d.active}
        <span
          class="rounded border border-success/40 bg-success/10 px-1.5 text-meta text-success-text"
        >
          active{d.active_revision != null ? ` r${d.active_revision}` : ''}
        </span>
        {#if lineage && d.revision != null && d.active_revision != null && d.revision !== d.active_revision}
          <span class="text-meta text-warn-text" data-testid="saved-vs-active">
            saved r{d.revision}, active r{d.active_revision}
          </span>
        {/if}
      {/if}
      {#if lineage && d.cloned_from}
        <span class="text-meta text-fg-3">cloned from <code>{d.cloned_from}</code></span>
      {/if}
    {/if}
  {/snippet}
  {#snippet actions()}
    <a class="link-meta" href={resolve(projectHref(listPath))}>{listLabel}</a>
  {/snippet}
</PageHeader>
