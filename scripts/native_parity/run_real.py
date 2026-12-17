#!/usr/bin/env python3
"""Run every real-weights writer of the Rust engine and judge what it wrote: the tier ``native-parity-real``.

    run_real.py --archive gpu.tar.zst --junit out.xml [--gpu 1] [--env-file scripts/test/test_inputs.env]
                [--only yolo26s-detect,plate-reader] [--work DIR] [--table real_models.toml] [--fresh] [--list]

Per model of ``real_models.toml``: make the public input files (``real_inputs.py``), the FP32 reference
(``real_oracle.py`` or ``real_faces.py``), run the model's one writer test from the nextest archive
(``scripts/test/gpu_device_tests.sh --harnesses-only --writer ..``, which owns the archive, the card switch and the
inputs file), then judge the files it wrote (``real_compare.py``: the bars of the ``native`` profile of
``scripts/bench/parity_gates.json`` and ``engine/kernels/precision_bars.toml``). The report is one JUnit file with one
test case per model (per judged figure where a model has several); a failed writer, a missing input, an oracle
that did not run, a judge that exits 1 (a bar missed) or 2 (an unusable input) is a failure, never a skip. The
exit status is 0 only when every case passed. References and inputs are cached in the work folder (``--fresh`` makes
them again): they are the frozen goldens of rung 3.

The archive is built once by the round (``gpu_device_tests.sh --build-archive``); this script never builds one.
JUnit: https://nexte.st/docs/machine-readable/junit/ (the same shape the device tier writes).
"""

from __future__ import annotations

import argparse
import re
import subprocess  # nosec B404  runs this repository's own scripts
import sys
import time
import tomllib
import xml.etree.ElementTree as ET  # nosec B405  writes a JUnit file, parses none
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
TABLE = Path(__file__).with_name('real_models.toml')
RUNNER = REPO_ROOT / 'scripts' / 'test' / 'gpu_device_tests.sh'
TOOLS = {
    'real_inputs': 'real_inputs.py',
    'real_oracle': 'real_oracle.py',
    'real_faces': 'real_faces.py',
    'real_compare': 'real_compare.py',
    'ocr_set': '../bench/ocr_precision_accuracy.py',
}
HOST_SECTION = 'native_parity'
HOST_INPUTS = {
    'OP_PARITY_MODELS': 'a folder of converted models, <name>/1/model.json',
    'OP_PARITY_SOURCES': 'a folder of the original .pt and .onnx files',
    'OP_PARITY_COCO': 'the COCO val2017 photo folder',
    'OP_PARITY_PLATES': 'the Open Images plates folder (images/, labels/)',
    'OP_PARITY_TEXT_PHOTOS': 'the COCO-Text photo folder',
    'OP_PARITY_WORDS': 'a word-crop parquet file (SVT)',
}
STEP_TIMEOUT_S = {'input': 1800, 'oracle': 5400, 'writer': 5400, 'judge': 1800}
_PLACEHOLDER = re.compile(r'\{([A-Za-z_][A-Za-z0-9_]*)\}')
_MISSING = re.compile(r'missing input [A-Za-z0-9_]+: [^\n"]*')


class NotRunError(Exception):
    """An input of a row is absent: the row fails as ``NOT RUN: missing input NAME: what it is``."""


@dataclass
class Case:
    """One junit test case."""

    name: str
    status: str = (
        'pass'  # pass, fail (a bar missed or a writer failed), error (an input is unusable)
    )
    message: str = ''
    output: str = ''
    seconds: float = 0.0


@dataclass
class Context:
    """What a run knows: where things are and how to run a command."""

    work: Path
    gpu: int
    env_file: Path
    archive: Path
    host: dict[str, str]
    base_env: list[str]
    run: Callable[[Sequence[str], int], tuple[int, str]]
    fresh: bool = False


def execute(command: Sequence[str], timeout_s: int) -> tuple[int, str]:
    """Run ``command``; ``(exit code, stdout and stderr)``. A timeout is exit 124 (the bound of every wait)."""
    try:
        done = subprocess.run(  # nosec B603  a fixed argument list, no shell
            list(command), capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except subprocess.TimeoutExpired as exc:
        partial = (
            exc.stdout.decode(errors='replace') if isinstance(exc.stdout, bytes) else exc.stdout
        )
        return 124, f'timed out after {timeout_s} s\n{(partial or "")[-2000:]}'
    return done.returncode, done.stdout + done.stderr


# ---- the inputs file and the table ---------------------------------------------------------------------------------


def parse_env_file(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    """``(lines before the first section, lines of each [section])`` of a ``NAME=value`` file (the format of
    ``gpu_device_tests.sh``, with or without ``export``: ``#`` comments, ``[package]`` headers, an empty value is an unfilled line). Nothing in
    it is executed."""
    base: list[str] = []
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        header = re.fullmatch(r'\[([a-z0-9_]+)\]', line)
        if header:
            current = header.group(1)
            sections.setdefault(current, [])
            continue
        match = re.fullmatch(r'(?:export\s+)?([A-Z][A-Z0-9_]*)=(.*)', line)
        if not match:
            raise ValueError(f'{path}: not a NAME=value line: {line}')
        if not match.group(2):
            continue
        # NAME=value without the `export` the file may carry: host_inputs() and the writer's env file read NAME first
        (base if current is None else sections[current]).append(
            f'{match.group(1)}={match.group(2)}'
        )
    return base, sections


def load_table(path: Path = TABLE) -> dict[str, Any]:
    """The table, checked: every row names a known writer, input and tool."""
    table = tomllib.loads(path.read_text(encoding='utf-8'))
    inputs = table.get('input', {})
    names: set[str] = set()
    for row in table.get('model', []):
        for key in ('name', 'package', 'writer', 'model', 'input', 'env', 'judges'):
            if key not in row:
                raise ValueError(f'{path}: a model has no {key!r}: {row}')
        if row['name'] in names:
            raise ValueError(f'{path}: model {row["name"]!r} is listed twice')
        names.add(row['name'])
        if row['input'] not in inputs:
            raise ValueError(
                f'{path}: {row["name"]}: input {row["input"]!r} is not an [input.*] table'
            )
        tools = [row['oracle'][0]] if 'oracle' in row else []
        tools += [judge[1] for judge in row['judges']]
        for tool in tools:
            if tool not in TOOLS:
                raise ValueError(f'{path}: {row["name"]}: unknown tool {tool!r}')
    return table


def host_inputs(sections: dict[str, list[str]]) -> dict[str, str]:
    return {k: v for k, _, v in (line.partition('=') for line in sections.get(HOST_SECTION, []))}


# ---- placeholders -------------------------------------------------------------------------------------------------


def values_for(ctx: Context, row: dict[str, Any]) -> dict[str, str]:
    """The placeholder values of a row (host inputs are resolved on use, so an unused one need not be set)."""
    name, input_id = row['name'], row['input']
    inputs = ctx.work / 'inputs' / input_id
    family = ''  # `{input_base}` is the first .u8 of the input, without its suffix
    variants = {f'out_{v}': str(ctx.work / 'out' / f'{name}.{v}') for v in row.get('variants', [])}
    return {
        **variants,
        'repo': str(REPO_ROOT),
        'work': str(ctx.work),
        'models': ctx.host.get('OP_PARITY_MODELS', ''),
        'sources': ctx.host.get('OP_PARITY_SOURCES', ''),
        'model_dir': str(Path(ctx.host.get('OP_PARITY_MODELS', '')) / row['model']),
        'inputs': str(inputs),
        'out': str(ctx.work / 'out' / name),
        'ref': str(ctx.work / 'ref' / f'{name}.npz'),
        'input_base': str(inputs / family),
        'input_file': str(inputs / family),
    }


def resolve(text: str, ctx: Context, values: dict[str, str]) -> str:
    """Fill ``{name}`` placeholders; an unset host input is a ``NotRunError`` naming it."""

    def fill(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in HOST_INPUTS:
            if not ctx.host.get(key):
                raise NotRunError(
                    f'missing input {key}: {HOST_INPUTS[key]} (section [{HOST_SECTION}] of {ctx.env_file})'
                )
            return ctx.host[key]
        if key in values:
            if key in ('models', 'sources', 'model_dir') and not ctx.host.get(
                'OP_PARITY_SOURCES' if key == 'sources' else 'OP_PARITY_MODELS'
            ):
                name = 'OP_PARITY_SOURCES' if key == 'sources' else 'OP_PARITY_MODELS'
                raise NotRunError(
                    f'missing input {name}: {HOST_INPUTS[name]} (section [{HOST_SECTION}] of {ctx.env_file})'
                )
            return values[key]
        return match.group(0)

    return _PLACEHOLDER.sub(fill, text)


def require_file(path: str, what: str) -> None:
    if not Path(path).exists():
        raise NotRunError(f'missing input {path}: {what}')


# ---- steps ----------------------------------------------------------------------------------------------------------


def tool_command(tool: str, args: Sequence[str]) -> list[str]:
    return [sys.executable, str(Path(__file__).parent / TOOLS[tool]), *args]


def make_input(
    ctx: Context, table: dict[str, Any], row: dict[str, Any], values: dict[str, str]
) -> None:
    spec = table['input'][row['input']]
    folder = ctx.work / 'inputs' / row['input']
    if not ctx.fresh and all((folder / f).exists() for f in spec['produces']):
        return
    args = [resolve(a, ctx, {**values, 'inputs': str(folder)}) for a in spec['args']]
    if spec.get('tool', 'real_inputs') == 'real_inputs':
        command = tool_command(
            'real_inputs',
            [spec['family'], '--out', str(folder), '--count', str(spec['count']), *args],
        )
    else:
        command = tool_command(spec['tool'], args)
    code, text = ctx.run(command, STEP_TIMEOUT_S['input'])
    if code != 0 or not all((folder / f).exists() for f in spec['produces']):
        raise StepError('input', code, text)


class StepError(Exception):
    """A step ended with an exit code that is not a verdict (an input, an oracle or a writer that did not run)."""

    def __init__(self, step: str, code: int, text: str) -> None:
        super().__init__(f'{step} exited {code}')
        self.step, self.code, self.text = step, code, text


def make_reference(ctx: Context, row: dict[str, Any], values: dict[str, str]) -> None:
    if 'oracle' not in row:
        return
    ref = Path(values['ref'])
    if not ctx.fresh and ref.exists():
        return
    ref.parent.mkdir(parents=True, exist_ok=True)
    tool, *args = row['oracle']
    code, text = ctx.run(
        tool_command(tool, [resolve(a, ctx, values) for a in args]), STEP_TIMEOUT_S['oracle']
    )
    if code != 0 or not ref.exists():
        raise StepError('oracle', code, text)


def run_writer(ctx: Context, row: dict[str, Any], values: dict[str, str]) -> str:
    """The row's writer, alone, through the device runner (once per variant of the row); returns the output."""
    variants = row.get('variants') or ['']
    texts = []
    Path(values['out']).parent.mkdir(parents=True, exist_ok=True)
    (ctx.work / 'logs').mkdir(parents=True, exist_ok=True)
    for variant in variants:
        mine = dict(values)
        extra: dict[str, str] = {}
        if variant:
            mine['out'] = f'{values["out"]}.{variant}'
            Path(mine['out']).mkdir(parents=True, exist_ok=True)
            extra = row['variant_env'][variant]
        tag = f'{row["name"]}.{variant}' if variant else row['name']
        env_lines = [f'{k}={resolve(v, ctx, mine)}' for k, v in {**row['env'], **extra}.items()]
        env_dir = ctx.work / 'rowenv'
        env_dir.mkdir(parents=True, exist_ok=True)
        env_file = env_dir / f'{tag}.env'
        env_file.write_text(
            '\n'.join([*ctx.base_env, f'[{row["package"]}]', *env_lines]) + '\n', encoding='utf-8'
        )
        command = [
            str(RUNNER),
            '--gpu', str(ctx.gpu),
            '--env-file', str(env_file),
            '--archive', str(ctx.archive),
            '--only', row['package'],
            '--writer', row['writer'],
            '--junit', str(ctx.work / 'logs' / f'{tag}.writer.xml'),
            '--log', str(ctx.work / 'logs' / f'{tag}.writer.log'),
        ]  # fmt: skip
        code, text = ctx.run(command, STEP_TIMEOUT_S['writer'])
        if code != 0:
            raise StepError('writer', code, text)
        texts.append(text)
    return '\n'.join(texts)


def judge_case(ctx: Context, row: dict[str, Any], judge: list[str], values: dict[str, str]) -> Case:
    label, tool, *args = judge
    name = row['name'] if len(row['judges']) == 1 else f'{row["name"]}::{label}'
    command = tool_command(tool, [resolve(a, ctx, values) for a in args])
    started = time.monotonic()
    code, text = ctx.run(command, STEP_TIMEOUT_S['judge'])
    case = Case(name, output=text, seconds=time.monotonic() - started)
    if code == 1:
        case.status, case.message = 'fail', f'{tool}: a bar was missed (exit 1)'
    elif code != 0:
        case.status, case.message = 'error', f'{tool}: an input is unusable (exit {code})'
    return case


def run_row(ctx: Context, table: dict[str, Any], row: dict[str, Any]) -> list[Case]:
    """Every case of one model; a step that cannot run makes the row's cases fail, naming what is missing."""
    values = values_for(ctx, row)
    names = (
        [row['name']]
        if len(row['judges']) == 1
        else [f'{row["name"]}::{j[0]}' for j in row['judges']]
    )
    started = time.monotonic()
    try:
        for key in ('model_dir',):
            values[key] = resolve(f'{{{key}}}', ctx, values)
        require_file(f'{values["model_dir"]}/model.json', 'the converted model folder of the row')
        if 'source' in row:
            require_file(
                f'{resolve("{sources}", ctx, values)}/{row["source"]}',
                'the original weights of the row',
            )
        for need in row.get('needs', []):
            require_file(resolve(need, ctx, values), 'a file the row reads')
        make_input(ctx, table, row, values)
        values['input_base'], values['input_file'] = _input_names(table, row, values)
        make_reference(ctx, row, values)
        text = run_writer(ctx, row, values)
    except NotRunError as exc:
        return [Case(n, 'fail', f'NOT RUN: {exc}') for n in names]
    except StepError as exc:
        found = _MISSING.search(exc.text)
        message = f'NOT RUN: {found.group(0)}' if found else f'{exc.step} failed: {exc}'
        return [Case(n, 'error', message, exc.text[-4000:]) for n in names]
    cases = [judge_case(ctx, row, judge, values) for judge in row['judges']]
    for case in cases:
        case.output = f'{text[-600:]}\n{case.output}'
        case.seconds += (time.monotonic() - started) / len(cases)
    return cases


def _input_names(
    table: dict[str, Any], row: dict[str, Any], values: dict[str, str]
) -> tuple[str, str]:
    """``({input_base}, {input_file})``: the first ``.u8`` of the row's input, with and without its suffix."""
    spec = table['input'][row['input']]
    first = next((f for f in spec['produces'] if f.endswith('.u8')), None)
    if first is None:
        return values['inputs'], values['inputs']
    return str(Path(values['inputs']) / first.removesuffix('.u8')), str(
        Path(values['inputs']) / first
    )


# ---- the report -----------------------------------------------------------------------------------------------------


def write_junit(cases: list[Case], path: Path) -> None:
    """One ``testsuite`` of ``native-parity-real``: ``failure`` for a missed bar or a failed writer, ``error`` for an
    unusable input, the judge's figures in ``system-out`` (a measured miss that ``auto`` accounts for is printed there)."""
    suite = ET.Element(
        'testsuite',
        name='native-parity-real',
        tests=str(len(cases)),
        failures=str(sum(c.status == 'fail' for c in cases)),
        errors=str(sum(c.status == 'error' for c in cases)),
    )
    for case in cases:
        node = ET.SubElement(
            suite,
            'testcase',
            name=case.name,
            classname='native_parity_real',
            time=f'{case.seconds:.2f}',
        )
        if case.status != 'pass':
            ET.SubElement(
                node, 'failure' if case.status == 'fail' else 'error', message=case.message
            )
        ET.SubElement(node, 'system-out').text = case.output
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(suite).write(path, encoding='utf-8', xml_declaration=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--archive', type=Path, help='the nextest archive of the device tier')
    parser.add_argument('--junit', type=Path, help='the JUnit file to write')
    parser.add_argument('--gpu', type=int, default=1, help='the card by PCI bus order (default 1)')
    parser.add_argument('--env-file', type=Path, default=REPO_ROOT / 'scripts/test/test_inputs.env')
    parser.add_argument('--only', default='', help='comma list of model names')
    parser.add_argument('--work', type=Path, default=REPO_ROOT / '.claude/tmp/native_parity_real')
    parser.add_argument('--table', type=Path, default=TABLE)
    parser.add_argument('--fresh', action='store_true', help='make the inputs and references again')
    parser.add_argument('--list', action='store_true', help='print the models and stop')
    return parser


def main(argv: list[str] | None = None, run: Callable[..., tuple[int, str]] = execute) -> int:
    args = build_parser().parse_args(argv)
    table = load_table(args.table)
    rows = table['model']
    if args.list:
        print('\n'.join(row['name'] for row in rows))
        return 0
    wanted = {n for n in args.only.split(',') if n}
    unknown = wanted - {row['name'] for row in rows}
    if unknown:
        print(f'unknown model(s): {sorted(unknown)}', file=sys.stderr)
        return 2
    if args.archive is None or args.junit is None or not args.archive.is_file():
        print(
            'needs --archive (a nextest archive: scripts/test/gpu_device_tests.sh --build-archive --archive FILE) '
            'and --junit',
            file=sys.stderr,
        )
        return 2
    if not args.env_file.is_file():
        print(f'no inputs file at {args.env_file}', file=sys.stderr)
        return 2
    base, sections = parse_env_file(args.env_file)
    ctx = Context(
        work=args.work.resolve(),
        gpu=args.gpu,
        env_file=args.env_file.resolve(),
        archive=args.archive.resolve(),
        host=host_inputs(sections),
        base_env=base,
        fresh=args.fresh,
        run=run,
    )
    cases: list[Case] = []
    for row in rows:
        if wanted and row['name'] not in wanted:
            continue
        try:
            done = run_row(ctx, table, row)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            done = [Case(row['name'], 'error', f'run_real crashed: {type(exc).__name__}: {exc}')]
        for case in done:
            print(f'{case.status.upper():5} {case.name} {case.message}')
        cases += done
    write_junit(cases, args.junit)
    return 0 if all(c.status == 'pass' for c in cases) else 1


if __name__ == '__main__':
    sys.exit(main())
