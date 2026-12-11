"""Narrow editorial-note check; this does not claim to verify business facts."""
import re


def has_unresolved_editor_notes(answer: str) -> bool:
    return bool(re.search(r'需由审核人|待(?:人工|审核人)?核实|审核人.{0,30}(?:核实|补充)|草稿不应视为|草稿未经审核',answer))
