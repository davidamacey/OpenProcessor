"""Wire models of chapter 12 (prints and books): examples, refusals, the interface rules
(chapter 12 INTERFACE sections 5, 6, 11 and 12), the export."""

from __future__ import annotations

from scripts.codegen import export_api_contracts as export


def test_the_typescript_export_reads_a_discriminated_union_as_a_union() -> None:
    # Pydantic writes `Field(discriminator=...)` as `oneOf` plus a `discriminator` mapping
    # (https://pydantic.dev/docs/validation/latest/concepts/unions/).
    schema = {
        'oneOf': [{'$ref': '#/$defs/A'}, {'$ref': '#/$defs/B'}],
        'discriminator': {'propertyName': 'kind'},
    }
    refs: set[str] = set()
    assert export.ts_type(schema, refs) == 'A | B'
    assert refs == {'A', 'B'}
