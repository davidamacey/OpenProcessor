<script lang="ts">
  /**
   * Where you are in the folders: "All folders" and one step per part of the path, each a link
   * back to its own level; the last is the folder shown. A folder offers its photos beside its
   * name, which opens them as the timeline narrowed by the folder.
   */
  import { resolve } from '$app/paths';
  import Icon from '$components/ui/Icon.svelte';
  import { foldersHref, trailOfPath } from '$lib/library/folderTrail';

  interface Props {
    path: string;
  }
  let { path }: Props = $props();
  const trail = $derived(trailOfPath(path));
</script>

{#if trail.length > 0}
  <nav aria-label="Where you are in Folders" class="mb-3" data-testid="folders-trail">
    <ol class="flex flex-wrap items-center gap-1 text-body text-fg-2">
      <li>
        <a class="btn-sm btn-ghost" href={resolve(foldersHref('') as '/')}>All folders</a>
      </li>
      {#each trail as step, i (step.path)}
        <li class="flex items-center gap-1">
          <Icon name="chevron-right" size={14} class="text-fg-3" />
          {#if i === trail.length - 1}
            <span class="font-medium text-fg-1" aria-current="page">{step.name}</span>
          {:else}
            <a class="btn-sm btn-ghost" href={resolve(foldersHref(step.path) as '/')}>
              {step.name}
            </a>
          {/if}
        </li>
      {/each}
    </ol>
  </nav>
{/if}
