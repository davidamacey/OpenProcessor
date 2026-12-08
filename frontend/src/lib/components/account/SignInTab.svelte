<script lang="ts">
  /** Sign-in: the password (when the person has one) and the passkeys. */
  import type { AccountView } from '$lib/api_account';
  import PasskeyList from './PasskeyList.svelte';
  import PasswordChangeForm from './PasswordChangeForm.svelte';

  interface Props {
    account: AccountView;
  }
  let { account }: Props = $props();
</script>

{#if account.user.has_password}
  <PasswordChangeForm hint={account.password_hint} />
{/if}
<PasskeyList />
