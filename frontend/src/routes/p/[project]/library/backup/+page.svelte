<script lang="ts">
  import { page } from '$app/state';
  import BackupAccess from '$components/backup/BackupAccess.svelte';
  import { isAdminSession } from '$lib/settings/sessionRole';
</script>

<BackupAccess admin={isAdminSession(page.data)} />
