<script lang="ts">
  /** A link already opened in this browser: the visit's cookie resumes it, no key is involved. */
  import { page } from '$app/state';
  import LinkGate from '$components/sharing/link/LinkGate.svelte';

  const linkId = page.params.link_id ?? '';
</script>

<LinkGate entry={{ kind: 'resume', linkId }} />
