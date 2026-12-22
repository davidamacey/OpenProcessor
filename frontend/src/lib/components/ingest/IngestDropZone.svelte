<script lang="ts">
  /**
   * The `/ingest` drop zone: a drag-drop target plus "Choose files" /
   * "Choose folder" file pickers. Emits the collected `IngestFile[]` —
   * owns no upload logic (Ingest UI plan §A.2). Files of a type the upload does not take are
   * left out of the selection, and the zone says how many.
   */
  import {
    collectFromDrop,
    collectFromInput,
    isAcceptedFile,
  } from '$lib/ingest/fileSource';
  import type { IngestFile } from '$lib/ingest/fileSource';
  import { plural } from '$lib/format/plural';

  interface Props {
    acceptedExtensions: string[];
    onselect: (files: IngestFile[]) => void;
    disabled?: boolean;
  }
  let { acceptedExtensions, onselect, disabled = false }: Props = $props();

  let dragOver = $state(false);
  let filesInput: HTMLInputElement | undefined = $state();
  let folderInput: HTMLInputElement | undefined = $state();

  /** How many types of left-out files the message names before it stops. */
  const NAMED_TYPES = 5;
  let leftOut = $state<{ count: number; types: string } | null>(null);

  function typeOf(path: string): string {
    const name = path.slice(path.lastIndexOf('/') + 1);
    const dot = name.lastIndexOf('.');
    return dot > 0 ? name.slice(dot).toLowerCase() : 'no extension';
  }

  function select(files: IngestFile[]): void {
    const accepted: IngestFile[] = [];
    const refused: IngestFile[] = [];
    for (const f of files) {
      (isAcceptedFile(f.relPath, acceptedExtensions) ? accepted : refused).push(f);
    }
    const types = [...new Set(refused.map((f) => typeOf(f.relPath)))];
    leftOut = refused.length
      ? {
          count: refused.length,
          types:
            types.slice(0, NAMED_TYPES).join(', ') +
            (types.length > NAMED_TYPES ? ', …' : ''),
        }
      : null;
    onselect(accepted);
  }

  function onFilesChange(e: Event): void {
    const input = e.currentTarget as HTMLInputElement;
    if (!input.files) return;
    select(collectFromInput(input.files));
    input.value = '';
  }

  async function onDrop(e: DragEvent): Promise<void> {
    e.preventDefault();
    dragOver = false;
    if (disabled) return;
    const items = e.dataTransfer?.items;
    if (!items) return;
    const collected: IngestFile[] = [];
    for await (const f of collectFromDrop(items)) {
      collected.push(f);
    }
    select(collected);
  }

  function onDragOver(e: DragEvent): void {
    e.preventDefault();
    if (!disabled) dragOver = true;
  }

  function onDragLeave(): void {
    dragOver = false;
  }
</script>

<div
  class="rounded-lg border-2 border-dashed p-8 text-center transition-colors {dragOver
    ? 'border-accent bg-accent-soft'
    : 'border-line-strong'} {disabled ? 'opacity-50' : ''}"
  ondrop={onDrop}
  ondragover={onDragOver}
  ondragleave={onDragLeave}
  role="region"
  aria-label="Drop images or a folder here"
>
  <p class="mb-3 text-body text-fg-2">Drag files or a folder here</p>
  <div class="flex justify-center gap-2">
    <button class="btn" type="button" {disabled} onclick={() => filesInput?.click()}>
      Choose files
    </button>
    <button class="btn" type="button" {disabled} onclick={() => folderInput?.click()}>
      Choose folder
    </button>
  </div>
  <div role="status">
    {#if leftOut}
      <p class="mt-3 text-meta text-warn-text" data-testid="ingest-left-out">
        {plural(leftOut.count, 'file')} left out ({leftOut.types}): not a type this upload
        takes.
      </p>
    {/if}
  </div>
  <input
    bind:this={filesInput}
    type="file"
    multiple
    accept={acceptedExtensions.join(',')}
    class="hidden"
    onchange={onFilesChange}
  />
  <input
    bind:this={folderInput}
    type="file"
    multiple
    webkitdirectory
    class="hidden"
    onchange={onFilesChange}
  />
</div>
