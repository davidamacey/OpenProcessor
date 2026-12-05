/**
 * Which library sidebar groups the person collapsed, kept for the tab.
 *
 * `sessionStorage` on purpose, like the other per-tab view state (`lastUsedProject`): the
 * server has no per-person UI preference store yet, and `localStorage` is not allowed for
 * state an API call cannot rebuild. A missing or unreadable value leaves every group open.
 */
const KEY = 'op.librarySidebar.collapsed';

function read(): string[] {
  try {
    const raw = JSON.parse(sessionStorage.getItem(KEY) ?? '[]') as unknown;
    return Array.isArray(raw)
      ? raw.filter((v): v is string => typeof v === 'string')
      : [];
  } catch {
    return [];
  }
}

function write(ids: string[]): void {
  try {
    sessionStorage.setItem(KEY, JSON.stringify(ids));
  } catch {
    // storage unavailable: the groups just open again with the next tab
  }
}

class SidebarGroups {
  collapsed = $state<string[]>(read());

  isCollapsed(id: string): boolean {
    return this.collapsed.includes(id);
  }

  setOpen(id: string, open: boolean): void {
    const rest = this.collapsed.filter((c) => c !== id);
    this.collapsed = open ? rest : [...rest, id];
    write(this.collapsed);
  }
}

export const sidebarGroups = new SidebarGroups();
