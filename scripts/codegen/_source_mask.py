"""Mask the comments and string literals of Swift and Kotlin source, so a scanner reads only code.

A brace in a string, a ``// func test`` in a comment or an ``XCTAssert`` in a doc comment must not move a
brace-matching scanner or satisfy an assertion search. ``mask`` returns the text with every comment and every
string literal (quotes kept, content blanked, newlines kept) replaced by spaces, so offsets and line numbers of the
result are those of the original. Swift string interpolation ``\\( ... )`` and Kotlin templates ``${ ... }`` hold code
and stay unmasked.

This is a scanner, not a parser: SwiftLint and ktlint have no rule for a test without an assertion, and a full
Swift or Kotlin grammar is more than a guard needs (see ``check_phone_tests.py``).
"""

from __future__ import annotations


class _Masker:
    def __init__(self, text: str, *, kotlin: bool) -> None:
        self.text = text
        self.kotlin = kotlin
        self.out = list(text)
        self.n = len(text)

    def blank(self, start: int, end: int) -> None:
        for k in range(start, min(end, self.n)):
            if self.out[k] != '\n':
                self.out[k] = ' '

    def line_comment(self, i: int) -> int:
        end = self.text.find('\n', i)
        end = self.n if end < 0 else end
        self.blank(i, end)
        return end

    def block_comment(self, i: int) -> int:
        depth, j = 1, i + 2
        while j < self.n and depth:
            if self.text.startswith('/*', j):
                depth, j = depth + 1, j + 2
            elif self.text.startswith('*/', j):
                depth, j = depth - 1, j + 2
            else:
                j += 1
        self.blank(i, j)
        return j

    def char_literal(self, i: int) -> int:
        end = self.text.find("'", i + 2 if self.text.startswith("'\\", i) else i + 1)
        self.blank(i + 1, end)
        return (end if end > 0 else i) + 1

    def interpolation(self, j: int) -> int | None:
        """The offset after an interpolation that starts at ``j`` (Swift ``\\(``, Kotlin ``${``), or ``None``."""
        if not self.kotlin and self.text.startswith('\\(', j):
            return self.code(j + 2, ')')
        if self.kotlin and self.text.startswith('${', j):
            return self.code(j + 2, '}')
        return None

    def string(self, i: int) -> int:
        triple = self.text.startswith('"""', i)
        j = i + (3 if triple else 1)
        while j < self.n:
            after = self.interpolation(j)
            if after is not None:
                j = after
            elif self.text[j] == '\\' and not (self.kotlin and triple):
                self.blank(j, j + 2)
                j += 2
            elif (triple and self.text.startswith('"""', j)) or (
                not triple and self.text[j] == '"'
            ):
                return j + (3 if triple else 1)
            else:
                self.blank(j, j + 1)
                j += 1
        return j

    def code(self, i: int, closer: str | None) -> int:
        """Scan code from ``i``; with ``closer``, return after its matching close (interpolation depth)."""
        opener = {')': '(', '}': '{'}.get(closer or '', '')
        depth = 0
        while i < self.n:
            char = self.text[i]
            if self.text.startswith('//', i):
                i = self.line_comment(i)
            elif self.text.startswith('/*', i):
                i = self.block_comment(i)
            elif char == '"':
                i = self.string(i)
            elif self.kotlin and char == "'":
                i = self.char_literal(i)
            elif closer and char == closer and depth == 0:
                return i + 1
            else:
                depth += (closer is not None) * ((char == opener) - (char == closer))
                i += 1
        return i


def mask(text: str, *, kotlin: bool) -> str:
    masker = _Masker(text, kotlin=kotlin)
    masker.code(0, None)
    return ''.join(masker.out)
