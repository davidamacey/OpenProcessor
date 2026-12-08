<script lang="ts">
  /**
   * The menu of a person's page: name or rename, hide or show, pin or unpin, forget, and the items that fill
   * the `person.menu` mount point (empty until a later chapter fills it).
   */
  import Menu, { type MenuItem } from '$components/ui/Menu.svelte';
  import type { Person } from '$contracts/ts/libraryWire';
  import { ACT_LABELS } from '$lib/library/bulkActions';
  import { SLOTS } from '$lib/library/slots';

  interface Props {
    person: Person;
    onrename: () => void;
    onhide: () => void;
    onpin: () => void;
    onforget: () => void;
  }
  let { person, onrename, onhide, onpin, onforget }: Props = $props();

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
      label: person.hidden ? ACT_LABELS.showPerson : ACT_LABELS.hidePerson,
      icon: person.hidden ? 'eye' : 'eye-off',
      hint: person.hidden
        ? 'Puts this person back on the People page.'
        : 'Keeps this person off the People page. Their photos stay in your library.',
      testid: 'person-menu-hide',
      onselect: onhide,
    },
    {
      id: 'pin',
      label: person.pinned ? 'Unpin' : 'Pin to the top',
      icon: 'pin',
      testid: 'person-menu-pin',
      onselect: onpin,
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
  triggerClass="btn touch:min-h-11"
  triggerTestid="person-menu"
/>
