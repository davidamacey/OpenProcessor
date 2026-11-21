<script lang="ts">
  /**
   * The menu of a person's page: name or rename, hide or show, forget, and the items that fill
   * the `person.menu` mount point (empty until a later chapter fills it).
   */
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
  import type { Person } from '$contracts/ts/libraryWire';
  import { SLOTS } from '$lib/library/slots';

  interface Props {
    person: Person;
    onrename: () => void;
    onhide: () => void;
    onforget: () => void;
  }
  let { person, onrename, onhide, onforget }: Props = $props();

  const items = $derived<MenuItem[]>([
    {
      id: 'rename',
      label: person.name ? 'Rename' : 'Name this person',
      icon: 'pencil',
      testid: 'person-menu-rename',
      onselect: onrename,
    },
    {
      id: 'hide',
      label: person.hidden ? 'Show in People' : 'Hide from People',
      icon: person.hidden ? 'eye' : 'eye-off',
      testid: 'person-menu-hide',
      onselect: onhide,
    },
    ...SLOTS['person.menu'].flatMap((fill) => fill(person)),
    {
      id: 'forget',
      label: 'Forget this person',
      icon: 'forget-person',
      tone: 'danger',
      testid: 'person-menu-forget',
      onselect: onforget,
    },
  ]);
</script>

<Menu
  label="More"
  {items}
  align="end"
  triggerClass="btn max-md:min-h-11"
  triggerTestid="person-menu"
/>
