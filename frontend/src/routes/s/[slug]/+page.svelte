<script lang="ts">
  /** A link with a custom address (`/s/<slug>`): the address is not secret, the password guards it. */
  import { page } from '$app/state';
  import LinkGate from '$components/sharing/link/LinkGate.svelte';

  const slug = page.params.slug ?? '';
</script>

<LinkGate entry={{ kind: 'slug', slug }} />
