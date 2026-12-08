<script lang="ts">
  /**
   * A search or things read the server refused because the library's photos are of another
   * search model than this install serves: the server's sentence and a link to the setting that
   * fixes it.
   */
  import { resolve } from '$app/paths';
  import ErrorState from '$components/ui/ErrorState.svelte';
  import { libraryHref } from '$lib/library/libraryUrl';

  interface Props {
    title: string;
    message: string;
  }
  let { title, message }: Props = $props();
</script>

<div class="flex flex-col gap-3" data-testid="encoder-mismatch">
  <ErrorState {title} {message} />
  <a
    class="btn self-start touch:min-h-11"
    href={resolve(libraryHref('/library/settings') as '/')}
    data-testid="encoder-mismatch-link"
  >
    Open the search model setting
  </a>
</div>
