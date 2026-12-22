<script lang="ts">
  /**
   * The end of "Send to project": what was copied, and a link into the workspace it went to. The
   * link is a real anchor (open in a new tab, copy the address) that also closes the dialog.
   */
  import { resolve } from '$app/paths';
  import Button from '$components/ui/Button.svelte';
  import type { SendToProjectJobResult } from '$contracts/ts/libraryWire';
  import { plural } from '$lib/format/plural';
  import { sentWords } from '$lib/library/sendToProject';
  import { projectHref } from '$lib/projectPaths';

  interface Props {
    result: SendToProjectJobResult;
    /** Whether the detected objects were sent with the photos. */
    includeItems: boolean;
    /** The workspace's display name, as the person knows it. */
    targetName: string;
    slug: string;
    onclose: () => void;
  }
  let { result, includeItems, targetName, slug, onclose }: Props = $props();
</script>

<div data-testid="send-done">
  <p class="text-body text-fg-1 tabular-nums" role="status">
    Sent {sentWords(
      result.n_photos_copied,
      result.n_video_stills_copied,
      includeItems ? result.n_items_copied + result.n_still_items_copied : null,
    )} to {targetName}.
  </p>
  {#if result.n_photos_failed > 0}
    <p class="mt-1 text-meta text-warn-text" data-testid="send-done-photos-failed">
      {plural(result.n_photos_failed, 'photo')}
      {result.n_photos_failed === 1 ? 'was' : 'were'} not copied.
    </p>
  {/if}
  {#if result.n_video_stills_failed > 0}
    <p class="mt-1 text-meta text-warn-text" data-testid="send-done-stills-failed">
      {plural(result.n_video_stills_failed, 'video still')}
      {result.n_video_stills_failed === 1 ? 'was' : 'were'} not copied.
    </p>
  {/if}
  {#if result.n_left_out_by_rules > 0}
    <p class="mt-1 text-meta text-warn-text" data-testid="send-done-left-out">
      {plural(result.n_left_out_by_rules, 'photo')} left out by your rules, or hidden or moved
      to the trash.
    </p>
  {/if}
  <a
    class="btn btn-primary mt-3 touch:min-h-11"
    href={resolve(projectHref('/workspace', slug) as '/')}
    title="Open {targetName} to label these photos and train a model"
    data-testid="send-open"
    data-sveltekit-preload-data="tap"
    onclick={onclose}
  >
    Open {targetName}
  </a>
</div>
<div class="mt-4 flex justify-end gap-2">
  <Button class="touch:min-h-11" onclick={onclose}>Close</Button>
</div>
