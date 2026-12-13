<script lang="ts">
  import PrivacyTable from '$components/privacy/PrivacyTable.svelte';
  import Section from '$components/ui/Section.svelte';
</script>

<Section
  title="Privacy"
  description="Choose whether the text on your objects is read and kept, and whether faces and plates are shown, blurred or hidden. Text that is already stored stays until whoever runs this installation removes it."
>
  <PrivacyTable />
</Section>
