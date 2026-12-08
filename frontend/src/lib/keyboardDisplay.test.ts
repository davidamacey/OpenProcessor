import { describe, expect, it } from 'vitest';
import { formatShortcutKey, formatShortcutKeyName } from './keyboardDisplay';

describe('formatShortcutKey', () => {
  it('renders arrow keys as glyphs, not the literal combo string', () => {
    expect(formatShortcutKey('arrowright')).toBe('→');
    expect(formatShortcutKey('arrowleft')).toBe('←');
  });

  it('capitalizes modifiers and single letters', () => {
    expect(formatShortcutKey('shift+n')).toBe('Shift+N');
    expect(formatShortcutKey('ctrl+shift+enter')).toBe('Ctrl+Shift+Enter');
  });

  it('title-cases multi-letter key names it does not special-case', () => {
    expect(formatShortcutKey('escape')).toBe('Esc');
  });
});

describe('formatShortcutKeyName', () => {
  it('names the arrow keys and leaves every other key as formatShortcutKey writes it', () => {
    expect(formatShortcutKeyName('arrowleft')).toBe('Left arrow');
    expect(formatShortcutKeyName('shift+arrowup')).toBe('Shift+Up arrow');
    expect(formatShortcutKeyName('ctrl+shift+enter')).toBe('Ctrl+Shift+Enter');
  });
});
