/**
 * Which library sidebar groups the person folded: one of their interface preferences
 * (`sidebar.collapsed_groups`, `uiPreferencesStore`), so a folded group stays folded on every
 * device and in every tab. Folding shows at once and is saved when the person lets go.
 */
import { uiPreferencesStore } from '$lib/uiPreferences.svelte';

class SidebarGroups {
  get collapsed(): string[] {
    return uiPreferencesStore.value.sidebar.collapsed_groups;
  }

  isCollapsed(id: string): boolean {
    return this.collapsed.includes(id);
  }

  setOpen(id: string, open: boolean): void {
    const rest = this.collapsed.filter((c) => c !== id);
    void uiPreferencesStore.commit({
      sidebar: { collapsed_groups: open ? rest : [...rest, id] },
    });
  }
}

export const sidebarGroups = new SidebarGroups();
