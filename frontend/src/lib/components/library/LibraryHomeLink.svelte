<script lang="ts">
  /**
   * The one next step of an empty library page: back to the library's home (the Photos grid).
   * One wording on every screen (UX rule 3.4: the same act has the same words); "Photos" alone
   * is ambiguous beside a Trash tab of that name.
   */
  import { resolve } from '$app/paths';
  import { libraryHref } from '$lib/library/libraryUrl';

  interface Props {
    /** The primary look; the one next step of an empty state is primary unless the page already has one. */
    primary?: boolean;
  }
  let { primary = true }: Props = $props();
</script>

<a
  class="btn touch:min-h-11 {primary ? 'btn-primary' : ''}"
  href={resolve(libraryHref('/library') as '/')}
  data-testid="library-home-link"
>
  Back to the library
</a>
