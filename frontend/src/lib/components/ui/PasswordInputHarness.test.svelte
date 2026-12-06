<script lang="ts">
  import PasswordInput from './PasswordInput.svelte';

  interface Props {
    autocomplete?: 'current-password' | 'new-password';
    showLabel?: string;
    disabled?: boolean;
  }
  let {
    autocomplete = 'current-password',
    showLabel,
    disabled = false,
  }: Props = $props();
  let value = $state('');
</script>

<form onsubmit={(e) => e.preventDefault()}>
  <PasswordInput
    id="pw-field"
    {autocomplete}
    {showLabel}
    {disabled}
    bind:value
    data-testid="pw"
    toggleTestid="pw-toggle"
  />
</form>
<p data-testid="pw-echo">{value}</p>
