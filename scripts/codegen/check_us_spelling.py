#!/usr/bin/env python3
"""Guard: user-visible text is US English.

The app's language is US English ("Favorites", "color", "canceled"). This scans
the text a person can read, never the identifiers around it:

* Svelte markup text and the quoted values of text-bearing attributes,
* string literals in TypeScript, JavaScript and Python that read as prose
  (they contain a space, or start with a capital letter),
* Markdown prose outside code spans, fenced blocks and link targets,
* the phone apps' string catalogs (the iPhone's ``.xcstrings``, the text of each
  Android ``strings.xml`` element).

A bare lowercase string such as ``'colour'`` is a wire value or key and is never
touched; neither are names joined by ``_``, ``-``, ``.``, ``/`` or ``:``
(``photo_colours``, ``colour:red``, ``/analyse``). Wire names, routes, enum
values, columns, env vars and config keys keep their spelling on purpose: they
are contracts and stored data.

Run ``check_us_spelling.py`` to list findings (exit 1 if any), or ``--fix`` to
rewrite them in place. ``PATHS`` below is what the hook and the test scan.
"""

from __future__ import annotations

import argparse
import io
import re
import subprocess
import sys
import tokenize
from collections.abc import Generator, Iterator
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

# Roots whose text is shown to people. src/db and migrations hold SQL, whose
# column names are data, so they are not scanned.
PATHS = (
    'frontend/src',
    'frontend/e2e',
    'src',
    'tests',
    'README.md',
    'INSTALLATION.md',
    'docs-site/docs',
    'docs/CURATION.md',
    'src/config',
    'examples',
    'openprocessor',
    'setup-openprocessor.sh',
    'scripts/setup.sh',
    'scripts/openprocessor.sh',
    'scripts/lib',
    'Makefile',
    'env.template',
    'phone/ios/Cropwright/Localizable.xcstrings',
    'phone/android/app/src/main/res/values/strings.xml',
)
SKIP_PREFIXES = (
    'src/db/',
    'tests/scripts/',
    'tests/research_scripts/',
    'src/clients/_video_engine_pb/',
    'clients/python/src/openprocessor_vision/_pb/',
    'docs-site/docs/api/',
)
SUFFIXES = {'.svelte', '.ts', '.js', '.py', '.md', '.mdx', '.json', '.sh', '.xcstrings'}
NAMED = {'openprocessor', 'Makefile', 'env.template', 'strings.xml'}
# This file and its test spell the words they search for.
SELF = {'scripts/codegen/check_us_spelling.py', 'tests/test_us_spelling.py'}

# UK word -> US word, matched whole and case-insensitively.
_STEMS = {
    'organis': 'organiz',
    'recognis': 'recogniz',
    'optimis': 'optimiz',
    'summaris': 'summariz',
    'initialis': 'initializ',
    'normalis': 'normaliz',
    'serialis': 'serializ',
    'authoris': 'authoriz',
    'prioritis': 'prioritiz',
    'minimis': 'minimiz',
    'maximis': 'maximiz',
    'realis': 'realiz',
    'customis': 'customiz',
    'personalis': 'personaliz',
    'visualis': 'visualiz',
    'categoris': 'categoriz',
    'synchronis': 'synchroniz',
    'finalis': 'finaliz',
    'utilis': 'utiliz',
    'analys': 'analyz',
}
_SUFFIXES = ('e', 'es', 'ed', 'er', 'ers', 'ing', 'ation', 'ations', 'able')
_WORDS = {
    'favourite': 'favorite',
    'favourites': 'favorites',
    'favourited': 'favorited',
    'unfavourite': 'unfavorite',
    'colour': 'color',
    'colours': 'colors',
    'coloured': 'colored',
    'colouring': 'coloring',
    'colourful': 'colorful',
    'grey': 'gray',
    'greys': 'grays',
    'greyed': 'grayed',
    'greying': 'graying',
    'centre': 'center',
    'centres': 'centers',
    'centred': 'centered',
    'centring': 'centering',
    'cancelled': 'canceled',
    'cancelling': 'canceling',
    'labelled': 'labeled',
    'labelling': 'labeling',
    'unlabelled': 'unlabeled',
    'mislabelled': 'mislabeled',
    'unlabelling': 'unlabeling',
    'behaviour': 'behavior',
    'behaviours': 'behaviors',
    'behavioural': 'behavioral',
    'catalogue': 'catalog',
    'catalogues': 'catalogs',
    'licence': 'license',
    'licences': 'licenses',
    'neighbour': 'neighbor',
    'neighbours': 'neighbors',
    'neighbouring': 'neighboring',
    'neighbourhood': 'neighborhood',
    'honour': 'honor',
    'honours': 'honors',
    'honoured': 'honored',
    'tyre': 'tire',
    'tyres': 'tires',
    'metre': 'meter',
    'metres': 'meters',
    'programme': 'program',
    'programmes': 'programs',
    'artefact': 'artifact',
    'artefacts': 'artifacts',
    'defence': 'defense',
    'offence': 'offense',
    'ageing': 'aging',
    'travelled': 'traveled',
    'travelling': 'traveling',
    'modelling': 'modeling',
    'judgement': 'judgment',
    'whilst': 'while',
    'amongst': 'among',
    'enrol': 'enroll',
    'enrolment': 'enrollment',
    'aluminium': 'aluminum',
    'sceptic': 'skeptic',
    'sceptical': 'skeptical',
}
for _stem, _us in _STEMS.items():
    for _suffix in _SUFFIXES:
        _WORDS[_stem + _suffix] = _us + _suffix
# "analyses" is also the noun plural of "analysis"; it stays.
del _WORDS['analyses']
_WORD_RE = re.compile(
    r'(?<![\w./:#$@\\`-])('
    + '|'.join(sorted(_WORDS, key=len, reverse=True))
    + r')(?![\w/@\\`-]|:\S)',
    re.IGNORECASE,
)

# A hyphen joins a UK word to a plain English partner ("machine-labelled",
# "unlabelled-object"); any other hyphenated token is a name (`media-analyse-worker`).
_PARTNER_BEFORE = (
    'machine|human|classifier|vlm|auto|nearest|picture|fully|partly|hand|self|semi|pre|re'
)
_PARTNER_AFTER = (
    'object|objects|dataset|model|sample|image|images|crop|crops|set|name|names|profile|and|blind'
)
_ALTERNATION = '|'.join(sorted(_WORDS, key=len, reverse=True))
_COMPOUND_RES = (
    re.compile(
        rf'(?<![\w./:#$@\\`-])((?:{_PARTNER_BEFORE})-)({_ALTERNATION})(?![\w/@\\`-]|:\S)', re.I
    ),
    re.compile(rf'(?<![\w./:#$@\\`-])({_ALTERNATION})(-(?:{_PARTNER_AFTER}))(?![\w/@\\`-])', re.I),
)
# What every pattern above needs somewhere in a file, spaces and hyphens aside: the cheap test before a file is parsed.
# A substring search is many times faster than the alternation, so it goes first ("coloured" is found by "colour").
_NEEDLES = tuple(w for w in _WORDS if not any(other in w for other in _WORDS if other != w))
_BARE_RE = re.compile(rf'\b(?:{_ALTERNATION})\b')
# A Python string that runs over a line: a triple-quoted f-string, or a backslash at the end of a line.
_PY_MULTILINE_RE = re.compile(r"""\b(?:f|rf|fr)(?:\"{3}|'{3})|\\\n""")
_PY_FSTRING_RE = re.compile(r"""\b(?:f|rf|fr)["']""")
# A line up to a point inside a string: code and whole strings, then an opening quote whose string has not ended.
_PY_IN_STRING_RE = re.compile(
    r"""(?:[^"'#]|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')*+(?:"(?:[^"\\]|\\.)*|'(?:[^'\\]|\\.)*)"""
)
_CODE_RE = re.compile(
    r'\b(SELECT|FROM|WHERE|INSERT|UPDATE|JOIN|NULL|AS|ORDER BY|GROUP BY|CREATE|ALTER|DROP|INDEX|TABLE'
    r'|CASE|WHEN|VALUES|CONFLICT|INTO|SET|BETWEEN|CHECK|REFERENCES|PRIMARY|ANALYZE|ANALYSE|Seq Scan|AND|END|ELSE|IN)\b'
    r'|%%|\{\"|\":|\w+_\w+, \w+, '
)
# A line carrying this marker names a contract (a field or a tool's own output) and keeps its spelling.
ALLOW_MARK = 'uk-ok'
_SKIP_ATTRS = {
    'class', 'style', 'href', 'src', 'id', 'for', 'name', 'type', 'role', 'value',
    'viewBox', 'd', 'fill', 'stroke', 'lang', 'rel', 'target', 'method', 'action',
    'bind:value', 'use:action', 'key',
}  # fmt: skip


def _restore_case(found: str, us: str) -> str:
    if found.isupper() and len(found) > 1:
        return us.upper()
    if found[0].isupper():
        return us[0].upper() + us[1:]
    return us


def _fix_prose(text: str, whole: str, offset: int) -> str:
    def allowed(at: int) -> bool:
        line = whole[whole.rfind('\n', 0, at) + 1 : (whole.find('\n', at) % (len(whole) + 1))]
        return ALLOW_MARK not in line

    def swap(m: re.Match[str]) -> str:
        if not allowed(offset + m.start()):
            return m.group(1)
        return _restore_case(m.group(1), _WORDS[m.group(1).lower()])

    def swap_before(m: re.Match[str]) -> str:
        word = m.group(2)
        if not allowed(offset + m.start()):
            return m.group(0)
        return m.group(1) + _restore_case(word, _WORDS[word.lower()])

    def swap_after(m: re.Match[str]) -> str:
        word = m.group(1)
        if not allowed(offset + m.start()):
            return m.group(0)
        return _restore_case(word, _WORDS[word.lower()]) + m.group(2)

    out = _WORD_RE.sub(swap, text)
    out = _COMPOUND_RES[0].sub(swap_before, out)
    return _COMPOUND_RES[1].sub(swap_after, out)


def _is_prose(body: str) -> bool:
    """A string literal that reads as text for a person, not a key or a value."""
    stripped = body.strip()
    if not stripped or _CODE_RE.search(stripped):
        return False
    return bool(re.search(r'\s', stripped)) or (stripped[0].isupper() and not stripped.isupper())


# (start, end, literal): `literal` ties the pieces of one template/f-string/attribute
# together so prose is judged on the whole text; -1 marks text that is always prose.
Span = tuple[int, int, int]
TEXT = -1


def _js_strings(text: str, start: int = 0, stop: int | None = None) -> Iterator[Span]:
    """Spans of the text inside JS string literals (template `${}` holes excluded)."""
    end = len(text) if stop is None else stop
    i = start
    while i < end:
        c = text[i]
        if text.startswith('//', i):
            nl = text.find('\n', i)
            i = end if nl < 0 else nl
        elif text.startswith('/*', i):
            close = text.find('*/', i + 2)
            i = end if close < 0 else close + 2
        elif c in '\'"':
            j = i + 1
            while j < end and text[j] != c and text[j] != '\n':
                j += 2 if text[j] == '\\' else 1
            yield (i + 1, j, i)
            i = j + 1
        elif c == '`':
            i = yield from _js_template(text, i + 1, end)
        else:
            i += 1


def _js_template(text: str, i: int, end: int) -> Generator[Span, None, int]:
    lit = i - 1
    seg = i
    while i < end and text[i] != '`':
        if text[i] == '\\':
            i += 2
        elif text.startswith('${', i):
            yield (seg, i, lit)
            depth, j = 1, i + 2
            while j < end and depth:
                depth += (text[j] == '{') - (text[j] == '}')
                j += 1
            yield from _js_strings(text, i + 2, j - 1)
            i = seg = j
        else:
            i += 1
    yield (seg, i, lit)
    return i + 1


def _py_spans(text: str, docstrings: bool) -> Iterator[Span]:
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def pos(rc: tuple[int, int]) -> int:
        return offsets[rc[0] - 1] + rc[1]

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return
    prev = None
    open_fstrings: list[int] = []
    for tok in tokens:
        if tok.type == tokenize.FSTRING_START:
            open_fstrings.append(pos(tok.start))
        elif tok.type == tokenize.FSTRING_END:
            open_fstrings.pop()
        elif tok.type == tokenize.FSTRING_MIDDLE:
            yield (pos(tok.start), pos(tok.end), open_fstrings[-1])
        elif tok.type == tokenize.STRING:
            s, e = pos(tok.start), pos(tok.end)
            raw = text[s:e]
            quote = re.match(r"[A-Za-z]*(\"\"\"|'''|\"|')", raw)
            if quote is None:
                continue
            q = quote.group(1)
            is_doc = q in ('"""', "'''") and prev in (
                tokenize.NEWLINE,
                tokenize.INDENT,
                None,
                tokenize.NL,
            )
            if q in ('"""', "'''") and not (is_doc and docstrings):
                continue  # embedded code, SQL or JSON, not text for a person
            yield (s + quote.end(), e - len(q), s)
        if tok.type not in (tokenize.COMMENT, tokenize.NL):
            prev = tok.type


def _svelte_spans(text: str) -> Iterator[Span]:
    """String spans and markup text of a Svelte file (script and style handled apart)."""
    i, n = 0, len(text)
    block = re.compile(r'<(script|style)\b[^>]*>(.*?)</\1>', re.DOTALL)
    while i < n:
        m = block.search(text, i)
        markup_end = m.start() if m else n
        yield from _markup_spans(text, i, markup_end)
        if not m:
            return
        if m.group(1) == 'script':
            yield from _js_strings(text, m.start(2), m.end(2))
        i = m.end()


def _markup_spans(text: str, start: int, end: int) -> Iterator[Span]:
    i = start
    while i < end:
        if text.startswith('<!--', i):
            close = text.find('-->', i)
            i = end if close < 0 else close + 3
        elif text[i] == '{':
            j = _brace_end(text, i, end)
            yield from _js_strings(text, i + 1, j)
            i = j + 1
        elif text[i] == '<' and re.match(r'</?[A-Za-z]', text[i : i + 3]):
            i = yield from _tag_spans(text, i, end)
        else:
            j = i
            while j < end and text[j] not in '{<':
                j += 1
            if j == i:
                j += 1
            yield (i, j, TEXT)
            i = j


def _brace_end(text: str, i: int, end: int) -> int:
    depth, j = 0, i
    while j < end:
        if text[j] in '\'"`':
            j = _skip_quoted(text, j, end)
            continue
        depth += (text[j] == '{') - (text[j] == '}')
        if depth == 0:
            return j
        j += 1
    return end


def _skip_quoted(text: str, i: int, end: int) -> int:
    q, j = text[i], i + 1
    while j < end and text[j] != q:
        j += 2 if text[j] == '\\' else 1
    return j + 1


def _tag_spans(text: str, i: int, end: int) -> Generator[Span, None, int]:
    j = i + 1
    while j < end and text[j] != '>':
        if text[j] == '{':
            k = _brace_end(text, j, end)
            yield from _js_strings(text, j + 1, k)
            j = k + 1
        elif text[j] in '"\'':
            close = _skip_quoted(text, j, end)
            attr = re.search(r'([\w:\-]+)=$', text[max(i, j - 40) : j])
            name = attr.group(1) if attr else ''
            if name not in _SKIP_ATTRS and not name.startswith(
                ('data-', 'on', 'bind:', 'class:', 'style:')
            ):
                yield from _attr_value_spans(text, j + 1, close - 1)
            j = close
        else:
            j += 1
    return j + 1


def _attr_value_spans(text: str, start: int, stop: int) -> Iterator[Span]:
    """An attribute value is prose text with optional `{expr}` holes."""
    seg = start
    j = start
    while j < stop:
        if text[j] == '{':
            yield (seg, j, start)
            k = _brace_end(text, j, stop)
            yield from _js_strings(text, j + 1, k)
            j = seg = k + 1
        else:
            j += 1
    yield (seg, stop, start)


def _md_spans(text: str) -> Iterator[Span]:
    """Prose in Markdown: outside fences, code spans, link targets and front matter keys."""
    pos = 0
    fenced = False
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(('```', '~~~')):
            fenced = not fenced
        elif not fenced:
            masked = re.sub(
                r'`[^`]*`|\]\([^)]*\)|<[^>]*>|https?://\S+', lambda m: '\0' * len(m.group(0)), line
            )
            for m in re.finditer(r'[^\0]+', masked):
                yield (pos + m.start(), pos + m.end(), TEXT)
        pos += len(line)


_SH_QUOTED = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'[^']*'")
_HEREDOC = re.compile(r"<<-?\s*[\"']?(\w+)[\"']?")


def _sh_spans(text: str) -> Iterator[Span]:
    """Quoted strings and heredoc bodies of a shell script; comments are not read by a person."""
    pos = 0
    ending: str | None = None
    for line in text.splitlines(keepends=True):
        if ending is not None:
            if line.strip() == ending:
                ending = None
            else:
                yield (pos, pos + len(line), TEXT)
        elif not line.lstrip().startswith('#'):
            for m in _SH_QUOTED.finditer(line):
                yield (pos + m.start() + 1, pos + m.end() - 1, pos + m.start())
            doc = _HEREDOC.search(line)
            ending = doc.group(1) if doc else None
        pos += len(line)


_ANDROID_TEXT = re.compile(r'<(string|item)\b[^>]*>(.*?)</\1>', re.DOTALL)


def _android_spans(text: str) -> Iterator[Span]:
    """The text of Android string resources; names are identifiers and comments are not read by a person."""
    for m in _ANDROID_TEXT.finditer(text):
        yield (m.start(2), m.end(2), TEXT)


def _commented_spans(text: str, marker: str) -> Iterator[Span]:
    """Text after `marker` on a line (env.template comments, Makefile help)."""
    pos = 0
    for line in text.splitlines(keepends=True):
        at = line.find(marker)
        if at >= 0 and (marker != '#' or line.lstrip().startswith('#')):
            yield (pos + at + len(marker), pos + len(line), TEXT)
        pos += len(line)


def _spans(path: str, text: str) -> Iterator[Span]:
    suffix = Path(path).suffix
    name = Path(path).name
    if suffix == '.sh' or name in {'openprocessor'}:
        yield from _sh_spans(text)
    elif name == 'env.template':
        yield from _commented_spans(text, '#')
    elif name == 'Makefile':
        yield from _commented_spans(text, '## ')
    elif suffix == '.svelte':
        yield from _svelte_spans(text)
    elif suffix in {'.ts', '.js', '.json', '.xcstrings'}:
        yield from _js_strings(text)
    elif name == 'strings.xml':
        yield from _android_spans(text)
    elif suffix == '.py':
        yield from _py_spans(text, docstrings=_reads_docstrings(path))
    elif suffix in {'.md', '.mdx'}:
        yield from _md_spans(text)


def _reads_docstrings(path: str) -> bool:
    return path.startswith(('src/schemas/', 'src/routers/'))


def _may_have_findings(path: str, text: str) -> bool:
    """False only for a file :func:`fixed_text` would leave as it is: most of the tree, told without parsing it.

    Outside the two folders whose docstrings are read, a Python file's text is in strings of one line, so a
    word in one comes after its opening quote on the same line; any other is in a comment, a docstring or a name."""
    lowered = text.lower()
    if not any(needle in lowered for needle in _NEEDLES):
        return False
    words = _BARE_RE.finditer(lowered)
    if Path(path).suffix != '.py' or _reads_docstrings(path) or _PY_MULTILINE_RE.search(lowered):
        return next(words, None) is not None
    for word in words:
        before = lowered[lowered.rfind('\n', 0, word.start()) + 1 : word.start()]
        # an f-string may hold strings of its own quote in its braces, so any word after the start of one counts
        if _PY_IN_STRING_RE.fullmatch(before) or _PY_FSTRING_RE.search(before):
            return True
    return False


def fixed_text(path: str, text: str) -> str:
    """The file text with every user-visible UK spelling replaced."""
    if not _may_have_findings(path, text):
        return text
    spans = list(_spans(path, text))
    literals: dict[int, list[str]] = {}
    for a, b, lit in spans:
        literals.setdefault(lit, []).append(text[a:b])
    prose = {lit for lit, parts in literals.items() if lit == TEXT or _is_prose('\0'.join(parts))}
    edits: set[tuple[int, int, str]] = set()
    for a, b, lit in spans:
        body = text[a:b]
        if lit in prose and _BARE_RE.search(body.lower()):
            new = _fix_prose(body, text, a)
            if new != body:
                edits.add((a, b, new))
    out = text
    for a, b, new in sorted(edits, reverse=True):
        out = out[:a] + new + out[b:]
    return out


def tracked_files() -> list[str]:
    out = subprocess.run(  # nosec B603 B607  fixed argv, git from PATH
        ['git', 'ls-files', '-z', *PATHS], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode()
    return [
        f
        for f in out.split('\0')
        if f
        and (Path(f).suffix in SUFFIXES or Path(f).name in NAMED)
        and (Path(f).suffix != '.json' or f.startswith(('src/config/', 'examples/')))
        and f not in SELF
        and not f.startswith(SKIP_PREFIXES)
    ]


def findings(files: list[str]) -> list[str]:
    found = []
    for f in files:
        text = (ROOT / f).read_text(encoding='utf-8', errors='ignore')
        new = fixed_text(f, text)
        if new == text:
            continue
        old_lines, new_lines = text.splitlines(), new.splitlines()
        for n, (a, b) in enumerate(zip(old_lines, new_lines, strict=False), 1):
            if a != b:
                found.append(f'{f}:{n}: {a.strip()[:140]}')
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--fix', action='store_true', help='rewrite the findings in place')
    parser.add_argument('files', nargs='*', help='limit to these tracked files')
    args = parser.parse_args()
    files = args.files or tracked_files()
    if args.fix:
        for f in files:
            p = ROOT / f
            text = p.read_text(encoding='utf-8')
            new = fixed_text(f, text)
            if new != text:
                p.write_text(new, encoding='utf-8')
                print(f'fixed {f}')
        return 0
    bad = findings(files)
    for line in bad:
        print(line)
    if bad:
        print(
            f'{len(bad)} line(s) use UK spelling in user-visible text; run with --fix',
            file=sys.stderr,
        )
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
