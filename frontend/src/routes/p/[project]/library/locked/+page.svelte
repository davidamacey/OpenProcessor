<script lang="ts">
  /** The locked folder: behind the PIN, the photos moved there. */
  import LockedGate from '$components/library/locked/LockedGate.svelte';
  import LockedGrid from '$components/library/locked/LockedGrid.svelte';
</script>

<LockedGate>
  {#snippet children(door)}
    <LockedGrid onextend={door.extend} onshut={door.shut} />
  {/snippet}
</LockedGate>
