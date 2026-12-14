import { describe, it, expect, vi } from 'vitest';
import { buildSlotKeymap } from './slotKeymap';
import { widgetTagSlot } from '$lib/test/fixtures/regionSlot';
import { aircraftTailNumberSlot } from '$lib/test/fixtures/aircraftTailNumberSlot';

const slotHandlers = {
  confirm: vi.fn(),
  reject: vi.fn(),
  markFalsePositive: vi.fn(),
  toggleEdit: vi.fn(),
  back: vi.fn(),
  advance: vi.fn(),
  saveAndExit: vi.fn(),
};

describe('buildSlotKeymap — widgetTagSlot (the standard region keymap)', () => {
  it('scan mode registers exactly enter/d/f/e/arrowleft/b/arrowright', () => {
    const entries = buildSlotKeymap(widgetTagSlot, false, slotHandlers);
    expect(entries.map((e) => e.combo)).toEqual([
      'enter',
      'd',
      'f',
      'e',
      'arrowleft',
      'b',
      'arrowright',
    ]);
  });

  it('scan mode wires each combo to the matching handler', () => {
    const entries = buildSlotKeymap(widgetTagSlot, false, slotHandlers);
    expect(entries.find((e) => e.combo === 'enter')?.fn).toBe(slotHandlers.confirm);
    expect(entries.find((e) => e.combo === 'd')?.fn).toBe(slotHandlers.reject);
    expect(entries.find((e) => e.combo === 'f')?.fn).toBe(slotHandlers.markFalsePositive);
    expect(entries.find((e) => e.combo === 'e')?.fn).toBe(slotHandlers.toggleEdit);
    expect(entries.find((e) => e.combo === 'arrowleft')?.fn).toBe(slotHandlers.back);
    expect(entries.find((e) => e.combo === 'b')?.fn).toBe(slotHandlers.back);
    expect(entries.find((e) => e.combo === 'arrowright')?.fn).toBe(slotHandlers.advance);
  });

  it('edit mode registers only enter/escape', () => {
    const entries = buildSlotKeymap(widgetTagSlot, true, slotHandlers);
    expect(entries.map((e) => e.combo)).toEqual(['enter', 'escape']);
    expect(entries.find((e) => e.combo === 'enter')?.fn).toBe(slotHandlers.saveAndExit);
    expect(entries.find((e) => e.combo === 'escape')?.fn).toBe(slotHandlers.toggleEdit);
  });
});

describe('buildSlotKeymap — aircraftTailNumberSlot (second-slot case, no falsePositiveState)', () => {
  const tailHandlers = {
    confirm: vi.fn(),
    reject: vi.fn(),
    // No markFalsePositive handler supplied — mirrors the slot having no
    // falsePositiveState / no markFalsePositive combo in its keymap.
    toggleEdit: vi.fn(),
    back: vi.fn(),
    advance: vi.fn(),
    saveAndExit: vi.fn(),
  };

  it('scan mode registers enter/d/e/arrowleft/arrowright — no f', () => {
    const entries = buildSlotKeymap(aircraftTailNumberSlot, false, tailHandlers);
    expect(entries.map((e) => e.combo)).toEqual([
      'enter',
      'd',
      'e',
      'arrowleft',
      'arrowright',
    ]);
    expect(entries.some((e) => e.combo === 'f')).toBe(false);
  });
});
