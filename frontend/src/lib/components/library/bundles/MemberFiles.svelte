<script lang="ts">
  /**
   * The other files of a photo that is several files, in the info panel's Files section: each
   * with its role in words and its name. Mounted through the `files` slot; a photo with no other
   * file shows nothing. A member whose original is missing (an edit recipe on its own) is listed
   * the same way: the library shows it once, here.
   */
  import Icon from '$components/ui/Icon.svelte';
  import type { PhotoDetail } from '$contracts/ts/libraryWire';
  import FileFacts from '$components/library/bundles/FileFacts.svelte';
  import { roleLook } from '$components/library/bundles/bundleView';

  let { photo }: { photo: PhotoDetail } = $props();
</script>

{#if photo.files.length > 0}
  <ul
    class="mt-2 flex flex-col gap-1.5"
    aria-label="Other files of this photo"
    data-testid="member-files"
  >
    {#each photo.files as file (file.path)}
      {@const look = roleLook(file.role)}
      <li
        class="flex items-start gap-2 text-body text-fg-1"
        title={look.help}
        data-role={file.role}
      >
        <Icon name={look.icon} size={16} class="mt-0.5 shrink-0 text-fg-3" />
        <span class="min-w-0">
          <span class="block text-meta text-fg-2" data-testid="member-role">
            {look.label}
          </span>
          <span class="block break-all" data-testid="member-name">
            {file.display_name}
          </span>
          <FileFacts
            format={file.format}
            sizeBytes={file.size_bytes}
            href={file.path}
            name={file.display_name}
          />
        </span>
      </li>
    {/each}
  </ul>
{/if}
