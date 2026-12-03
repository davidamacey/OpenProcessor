<script lang="ts">
  import { page } from '$app/state';
  import PartnerPage from '$lib/components/sharing/recipient/PartnerPage.svelte';

  const partnerId = $derived(page.params.partner_id ?? '');
</script>

{#key partnerId}
  <PartnerPage {partnerId} />
{/key}
