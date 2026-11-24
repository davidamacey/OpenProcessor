import { describe, expect, it } from 'vitest';
import models from '$contracts/openapi/library_models.json';
import {
  MOOD_WORDS,
  NO_MOOD,
  PRESETS,
  STATE_TABS,
  STATE_WORDS,
  moodWord,
  presetFacts,
} from './memoryWords';

type Spec = { enum?: string[]; anyOf?: { enum?: string[] }[] };
const schemas = models.components.schemas as unknown as Record<
  string,
  { properties: Record<string, Spec> }
>;

function enumOf(schema: string, field: string): string[] {
  const spec = schemas[schema]!.properties[field]!;
  return spec.enum ?? spec.anyOf!.find((b) => b.enum)!.enum!;
}

describe('the words for the values the contract fixes', () => {
  it('has a word for every memory state, and a tab for each', () => {
    expect(Object.keys(STATE_WORDS).sort()).toEqual(enumOf('MemoryCard', 'state').sort());
    expect([...STATE_TABS].sort()).toEqual(enumOf('MemoryCard', 'state').sort());
  });

  it('has a word for every mood of a memory and of a track', () => {
    const moods = enumOf('MusicTrack', 'mood').sort();
    expect(Object.keys(MOOD_WORDS).sort()).toEqual(moods);
    expect(enumOf('MemoryCard', 'mood').sort()).toEqual(moods);
    expect(moodWord('calm')).toBe('Calm');
    expect(moodWord(null)).toBe(NO_MOOD);
  });

  it('has a size for every render preset', () => {
    expect(Object.keys(PRESETS).sort()).toEqual(enumOf('RenderRequest', 'preset').sort());
    expect(presetFacts('portrait_1080p')).toMatchObject({ width: 1080, height: 1920 });
    expect(presetFacts('imax')).toBeNull();
  });
});
