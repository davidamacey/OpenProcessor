/**
 * What the command palette lists and how typing narrows it: one command per sidebar screen
 * (`NAV_ENTRIES`), one per served rule preset ("New smart album: Large files") and the keyboard
 * shortcuts. Labels and helps of presets are the server's; the screens' are the sidebar's.
 */
import type { IconName } from '$components/ui/iconRegistry';
import type { RulePreset } from '$contracts/ts/libraryWire';
import { libraryHref } from '$lib/library/libraryUrl';
import { LIBRARY_NAV_GROUPS, type LibraryNavEntry } from '$lib/library/navEntries';

export interface Command {
  id: string;
  kind: 'screen' | 'preset' | 'shortcuts';
  label: string;
  /** A second line: the sidebar group of a screen, or a preset's served help. */
  hint: string | null;
  icon: IconName;
  /** Where the command goes; null for a command that acts on the page (the shortcuts). */
  href: string | null;
}

export function buildCommands(
  entries: readonly LibraryNavEntry[],
  presets: readonly RulePreset[],
  slug?: string,
): Command[] {
  const heading = (id: string): string | null =>
    LIBRARY_NAV_GROUPS.find((g) => g.id === id)?.heading ?? null;
  return [
    ...entries.map((e): Command => ({
      id: `screen:${e.id}`,
      kind: 'screen',
      label: e.label,
      hint: heading(e.group),
      icon: e.icon,
      href: libraryHref(e.path, slug),
    })),
    ...presets.map((p): Command => ({
      id: `preset:${p.preset_id}`,
      kind: 'preset',
      label: `New smart album: ${p.title}`,
      hint: p.help,
      icon: 'smart-album',
      href: `${libraryHref('/library/smart-albums/new', slug)}?preset=${encodeURIComponent(p.preset_id)}`,
    })),
    {
      id: 'shortcuts',
      kind: 'shortcuts',
      label: 'Show keyboard shortcuts',
      hint: null,
      icon: 'keyboard',
      href: null,
    },
  ];
}

/** The commands that hold every word typed (in the label or the hint, in any case); labels
 *  that start with the words come first. Nothing typed lists them all. */
export function matchCommands(commands: readonly Command[], typed: string): Command[] {
  const words = typed.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) return [...commands];
  const text = (c: Command): string => `${c.label} ${c.hint ?? ''}`.toLowerCase();
  const hits = commands.filter((c) => words.every((w) => text(c).includes(w)));
  const first = typed.trim().toLowerCase();
  const starts = hits.filter((c) => c.label.toLowerCase().startsWith(first));
  return [...starts, ...hits.filter((c) => !starts.includes(c))];
}
