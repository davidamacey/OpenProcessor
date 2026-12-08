import { describe, expect, it } from 'vitest';
import models from '$contracts/openapi/library_models.json';
import {
  MOOD_WORDS,
  RENDER_STATUS_WORDS,
  RENDER_ACTIVE,
  NO_MOOD,
  PRESETS,
  STAGE_DRAFT,
  STAGE_WORDS,
  STATE_TABS,
  STATE_HELP,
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
    expect(Object.keys(STATE_HELP).sort()).toEqual(enumOf('MemoryCard', 'state').sort());
  });

  it('has a word for every memory stage, and the draft stage is one of them', () => {
    expect(Object.keys(STAGE_WORDS).sort()).toEqual(enumOf('MemoryCard', 'stage').sort());
    expect(STAGE_WORDS).toHaveProperty(STAGE_DRAFT);
  });

  it('has a word for every mood of a memory and of a track', () => {
    const moods = enumOf('MusicTrack', 'mood').sort();
    expect(Object.keys(MOOD_WORDS).sort()).toEqual(moods);
    expect(enumOf('MemoryCard', 'mood').sort()).toEqual(moods);
    expect(moodWord('calm')).toBe('Calm');
    expect(moodWord(null)).toBe(NO_MOOD);
    expect(NO_MOOD).toBe('None');
  });

  it('has a size for every render preset', () => {
    expect(Object.keys(PRESETS).sort()).toEqual(enumOf('RenderRequest', 'preset').sort());
    expect(presetFacts('portrait_1080p')).toMatchObject({ width: 1080, height: 1920 });
    expect(presetFacts('imax')).toBeNull();
  });

  it('has a word for every render status, and the active ones are among them', () => {
    expect(Object.keys(RENDER_STATUS_WORDS).sort()).toEqual(
      enumOf('Render', 'status').sort(),
    );
    for (const active of RENDER_ACTIVE)
      expect(RENDER_STATUS_WORDS).toHaveProperty(active);
  });
});
