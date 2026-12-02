import { describe, expect, it } from 'vitest';
import { LIBRARY_NAV_GROUPS, NAV_ENTRIES } from '$lib/library/navEntries';
import { buildCommands, matchCommands } from './commands';

const presets = [
  {
    preset_id: 'big_files',
    title: 'Large files',
    help: 'Photos of 20 MB or more.',
    rule: { match: 'all', rules: [] },
  },
  {
    preset_id: 'recent',
    title: 'Recent favourites',
    help: 'Favourites from this year.',
    rule: { match: 'all', rules: [] },
  },
];
const commands = buildCommands(NAV_ENTRIES, presets, 'holiday');

describe('the commands', () => {
  it('has one command for every sidebar screen, in the sidebar order', () => {
    const screens = commands.filter((c) => c.kind === 'screen');
    expect(screens.map((c) => c.label)).toEqual(NAV_ENTRIES.map((e) => e.label));
    expect(screens.find((c) => c.label === 'Jobs')?.href).toBe('/p/holiday/library/jobs');
  });

  it('names the group of a screen as its hint', () => {
    const jobs = commands.find((c) => c.label === 'Jobs')!;
    expect(jobs.hint).toBe(LIBRARY_NAV_GROUPS.find((g) => g.id === 'server')!.heading);
  });

  it('has one command for every served preset, with its help as the hint', () => {
    const made = commands.filter((c) => c.kind === 'preset');
    expect(made.map((c) => c.label)).toEqual([
      'New smart album: Large files',
      'New smart album: Recent favourites',
    ]);
    expect(made[0]!.href).toBe('/p/holiday/library/smart-albums/new?preset=big_files');
    expect(made[0]!.hint).toBe('Photos of 20 MB or more.');
  });

  it('has the keyboard shortcuts, which has no address', () => {
    const sheet = commands.find((c) => c.kind === 'shortcuts')!;
    expect(sheet.label).toBe('Show keyboard shortcuts');
    expect(sheet.href).toBeNull();
  });

  it('has no preset commands when no preset was served', () => {
    expect(
      buildCommands(NAV_ENTRIES, [], 'holiday').some((c) => c.kind === 'preset'),
    ).toBe(false);
  });
});

describe('matching what was typed', () => {
  it('lists every command for nothing typed', () => {
    expect(matchCommands(commands, '')).toEqual(commands);
    expect(matchCommands(commands, '   ')).toEqual(commands);
  });

  it('keeps the commands that hold every typed word, in any case', () => {
    expect(matchCommands(commands, 'JOBS').map((c) => c.label)).toEqual(['Jobs']);
    expect(matchCommands(commands, 'smart large').map((c) => c.label)).toEqual([
      'New smart album: Large files',
    ]);
  });

  it('also looks in the hint', () => {
    expect(matchCommands(commands, '20 MB').map((c) => c.label)).toEqual([
      'New smart album: Large files',
    ]);
  });

  it('puts a label that starts with the words before one that only holds them', () => {
    const got = matchCommands(commands, 'photos').map((c) => c.label);
    expect(got[0]).toBe('Photos');
  });

  it('finds nothing for words nothing holds', () => {
    expect(matchCommands(commands, 'zzzz')).toEqual([]);
  });
});
