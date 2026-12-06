<script lang="ts">
  /**
   * The one password field: an input plus a show/hide toggle, so a long password can be checked
   * while it is typed on a phone (GOV.UK Design System "Password input"; NCSC password guidance;
   * WCAG 2.2 SC 3.3.8 Accessible Authentication). Hidden by default.
   *
   * The toggle is a native button (Enter and Space work) with `aria-pressed`, so its accessible
   * name stays the same in both states: WAI-ARIA APG Button pattern, "the label on a toggle does
   * not change when its state changes". Two fields in one form pass distinct `showLabel`s.
   *
   * `autocomplete` is required and kept in both states so password managers and iOS Passwords
   * still fill and save it. Spellcheck, autocapitalize and autocorrect are off: shown as text, a
   * phone would otherwise capitalise or "correct" the password (GOV.UK: spellcheck can leak it).
   * Submitting the form hides it again, so the browser never files it as a plain-text entry.
   */
  import type { HTMLInputAttributes } from 'svelte/elements';
  import Button from './Button.svelte';

  interface Props extends Omit<
    HTMLInputAttributes,
    'type' | 'value' | 'id' | 'autocomplete' | 'class'
  > {
    id: string;
    value?: string;
    autocomplete: 'current-password' | 'new-password' | 'one-time-code' | 'off';
    /** The toggle's accessible name; distinct per field when a form has two. */
    showLabel?: string;
    toggleTestid?: string;
    /** Extra classes for the input. */
    class?: string;
  }
  let {
    id,
    value = $bindable(''),
    autocomplete,
    showLabel = 'Show password',
    toggleTestid,
    class: className = '',
    disabled,
    ...rest
  }: Props = $props();

  let shown = $state(false);
  let field: HTMLInputElement | undefined = $state();

  $effect(() => {
    const form = field?.form;
    if (!form) return;
    const hide = () => {
      // Set synchronously: the browser reads the field during this submit event.
      if (field) field.type = 'password';
      shown = false;
    };
    form.addEventListener('submit', hide);
    return () => form.removeEventListener('submit', hide);
  });
</script>

<div class="flex gap-2">
  <input
    {...rest}
    bind:this={field}
    {id}
    class="input min-w-0 flex-1 {className}"
    type={shown ? 'text' : 'password'}
    {autocomplete}
    {disabled}
    spellcheck="false"
    autocapitalize="none"
    autocorrect="off"
    bind:value
  />
  <Button
    variant="ghost"
    class="touch:min-h-11 touch:min-w-11"
    icon={shown ? 'eye-off' : 'eye'}
    aria-label={showLabel}
    aria-pressed={shown}
    aria-controls={id}
    {disabled}
    onclick={() => (shown = !shown)}
    data-testid={toggleTestid}
  />
</div>
