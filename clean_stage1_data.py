#!/usr/bin/env python3
"""Clean DST wiki raw pages into structured JSONL using mwparserfromhell.

This script performs the first cleanup pass only:
- extract infobox-like templates into structured fields
- parse quote-style list entries into structured records when possible
- remove render-only noise such as galleries, tabbers, clear markers, and nav helpers
- emit a cleaned JSONL file for downstream LLM polishing / QA generation
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mwparserfromhell

DEFAULT_INPUT = Path("stage3_intermediate.jsonl")
DEFAULT_OUTPUT = Path("stage1_cleaned.jsonl")

RE_HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$")
RE_BULLET_QUOTE = re.compile(
    r'^\*+\s*(?P<icons>(?:\[\[File:[^\]]+\]\]\s*)*)'
    r'(?P<name>.+?)(?:\s*[-–—]\s*|:\s*)["“](?P<quote>.*)["”]\s*$'
)
RE_BULLET_SIMPLE = re.compile(r"^\*+\s*(?P<text>.+?)\s*$")
RE_REMOVE_BLOCKS = [
    re.compile(r"(?is)<gallery\b.*?</gallery>"),
    re.compile(r"(?is)<tabber\b.*?</tabber>"),
]
RE_REMOVE_MARKERS = [
    re.compile(r"\{\{\s*clear(?:\|[^}]*)?\s*\}\}", re.IGNORECASE),
    re.compile(r"\{\{\s*Navbutton/Separation\s*\}\}", re.IGNORECASE),
    re.compile(r"__NOTOC__", re.IGNORECASE),
    re.compile(r"(?im)^\s*(?:Gallery|Assets)\s*$"),
    re.compile(r"\[\[(?:Category|[A-Za-z][\w-]{1,24}):[^\]]+\]\]", re.IGNORECASE),
]
RE_REMOVE_SELF_CLOSING = [
    re.compile(r"<references\s*/?>", re.IGNORECASE),
]
RE_RENDER_NOISE_WORDS = re.compile(r"\b(?:thumb|frameless|border|left|right|center|\d+px)\b", re.IGNORECASE)
RE_INLINE_ARTIFACTS = [
    re.compile(r"\|\s*link\s*=\s*[^\s|)]+", re.IGNORECASE),
    re.compile(r"\(\s*only\s*\)", re.IGNORECASE),
]
RE_NON_CONTENT_TEXT = re.compile(r"^[\W_]+$", re.UNICODE)
RE_CATEGORY_LINE = re.compile(r"^\s*Category\s*:\s*", re.IGNORECASE)
RE_INTERWIKI_LINE = re.compile(r"^\s*[a-z]{2,3}(?:-[a-z0-9]+)?\s*:\s*\S", re.IGNORECASE)

DLC_TEMPLATE_LABELS = {
    "sw": "Shipwrecked DLC",
    "ham": "Hamlet DLC",
    "rog": "Reign of Giants DLC",
    "dst": "Don't Starve Together",
}

TEMPLATE_NAME_NORMALIZATION = {
    "quotes": "Quotes",
    "quote": "Quote",
    "scrapbook info": "Scrapbook Info",
}

TEMPLATE_REMOVE_NAMES = {
    "clear",
    "navbutton/separation",
    "navbutton",
    "mobs",
    "naturally spawning objects",
    "event",
    "sanity",
    "hp",
    "hunger",
    "characters",
    "craftable items",
    "see also",
    "exclusivity",
    "clear mobile infobox",
}

TEMPLATE_KEEP_AS_STRUCTURED = {
    "object infobox",
    "item infobox",
    "update infobox",
    "scrapbook info",
    "quotes",
    "quote",
    "recipe",
}


@dataclass
class Section:
    level: int
    title: str
    raw_lines: list[str]


def normalize_name(name: str) -> str:
    return TEMPLATE_NAME_NORMALIZATION.get(name.strip().lower(), name.strip())


def classify_template(name: str) -> str:
    lowered = name.strip().lower()
    if lowered.endswith("infobox"):
        return "infobox"
    if lowered in {"quotes", "quote"}:
        return "quotes"
    if lowered == "recipe":
        return "recipe"
    if lowered in TEMPLATE_REMOVE_NAMES:
        return "noise"
    return "other"


def strip_wrapping_quotes(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        return text[1:-1].strip()
    return text


def finalize_clean_text(value: str) -> str:
    text = value
    for pattern in RE_INLINE_ARTIFACTS:
        text = pattern.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"(?:\s+(?:Gallery|Assets))+(?:\s*)$", "", text, flags=re.IGNORECASE)
    text = text.strip(" |:/,-")
    if not text or RE_NON_CONTENT_TEXT.fullmatch(text):
        return ""
    return strip_wrapping_quotes(text)


def _template_positional_values(template) -> list[str]:
    values: list[str] = []
    for param in template.params:
        key = str(param.name).strip()
        if key.isdigit() or key == "":
            values.append(str(param.value).strip())
    return values


def render_inline_template(template) -> str | None:
    name = str(template.name).strip().lower()
    if not name:
        return None

    if name in DLC_TEMPLATE_LABELS:
        return f"({DLC_TEMPLATE_LABELS[name]})"

    if name.startswith("pic"):
        positional = _template_positional_values(template)
        if positional:
            # pic-like templates are usually {{pic|size|label}} or {{Pic32|label}}.
            label = positional[-1]
            return finalize_clean_text(mwparserfromhell.parse(label).strip_code().strip())
        if template.params:
            first = str(template.params[0].value).strip()
            return finalize_clean_text(mwparserfromhell.parse(first).strip_code().strip())
        return ""

    return None


def drop_non_content_lines(text: str) -> str:
    kept: list[str] = []
    previous_blank = True
    for line in text.splitlines():
        stripped = line.strip()
        if RE_CATEGORY_LINE.match(stripped):
            continue
        if RE_INTERWIKI_LINE.match(stripped):
            continue
        if not stripped:
            if not previous_blank:
                kept.append("")
            previous_blank = True
            continue
        kept.append(line)
        previous_blank = False
    return "\n".join(kept).strip()


def build_clean_text_from_sections(sections: list[dict]) -> str:
    blocks: list[str] = []
    for section in sections:
        title = section.get("title", "")
        body = section.get("text", "").strip()
        if not body:
            continue
        if title == "__lead__":
            blocks.append(body)
            continue
        blocks.append(f"{title}\n\n{body}")
    return "\n\n".join(blocks).strip()


def is_noise_section_title(title: str) -> bool:
    candidate = title.strip()
    if not candidate:
        return True
    if RE_CATEGORY_LINE.match(candidate):
        return True
    if RE_INTERWIKI_LINE.match(candidate):
        return True
    return False


def clean_inline_text(value: str) -> str:
    code = mwparserfromhell.parse(value)
    for template in list(code.filter_templates(recursive=True)):
        replacement = render_inline_template(template)
        if replacement is None:
            continue
        code.replace(template, replacement)

    text = str(code)
    text = re.sub(r"\[\[File:[^\]]+\]\]", "", text, flags=re.IGNORECASE)
    text = mwparserfromhell.parse(text).strip_code().strip()
    text = re.sub(r"\s+", " ", text)
    text = RE_RENDER_NOISE_WORDS.sub("", text)
    return finalize_clean_text(text)


def extract_template_params(template) -> dict[str, str]:
    params: dict[str, str] = {}
    for param in template.params:
        key = str(param.name).strip()
        if not key:
            continue
        raw_value = str(param.value).strip()
        params[key] = raw_value
    return params


def extract_template_params_clean(template) -> dict[str, str]:
    params: dict[str, str] = {}
    for param in template.params:
        key = str(param.name).strip()
        if not key:
            continue
        raw_value = str(param.value).strip()
        params[key] = clean_inline_text(raw_value)
    return params


def remove_noise_markers(text: str) -> str:
    cleaned = text
    for pattern in RE_REMOVE_BLOCKS:
        cleaned = pattern.sub("\n", cleaned)
    for pattern in RE_REMOVE_MARKERS:
        cleaned = pattern.sub("", cleaned)
    for pattern in RE_REMOVE_SELF_CLOSING:
        cleaned = pattern.sub("", cleaned)
    return cleaned


def split_sections(text: str) -> list[Section]:
    sections: list[Section] = []
    current_level = 0
    current_title = "__lead__"
    current_lines: list[str] = []

    for line in text.splitlines():
        match = RE_HEADING.match(line)
        if match:
            sections.append(Section(level=current_level, title=current_title, raw_lines=current_lines))
            current_level = len(match.group(1))
            current_title = clean_inline_text(match.group(2))
            current_lines = []
            continue
        current_lines.append(line)

    sections.append(Section(level=current_level, title=current_title, raw_lines=current_lines))
    return sections


def parse_list_entries(section_title: str, lines: Iterable[str]) -> list[dict]:
    entries: list[dict] = []
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("*"):
            continue

        match = RE_BULLET_QUOTE.match(stripped)
        if match:
            name = clean_inline_text(match.group("name"))
            quote = clean_inline_text(match.group("quote"))
            icons = clean_inline_text(match.group("icons")) if match.group("icons") else ""
            entries.append(
                {
                    "section": section_title,
                    "kind": "quote",
                    "name": name,
                    "quote": quote,
                    "icons": icons,
                }
            )
            continue

        simple = RE_BULLET_SIMPLE.match(stripped)
        if simple:
            text = clean_inline_text(simple.group("text"))
            if text:
                entries.append(
                    {
                        "section": section_title,
                        "kind": "bullet",
                        "text": text,
                    }
                )

    return entries


def remove_templates_from_code(code, extracted_templates: list[dict]) -> None:
    removable = []
    for template in code.filter_templates(recursive=False):
        name = normalize_name(str(template.name))
        lowered = name.lower()
        if classify_template(name) in {"infobox", "quotes", "recipe"}:
            extracted_templates.append(
                {
                    "template": name,
                    "kind": classify_template(name),
                    "params_raw": extract_template_params(template),
                    "params_clean": extract_template_params_clean(template),
                }
            )
            removable.append(template)
            continue
        if lowered in TEMPLATE_REMOVE_NAMES:
            removable.append(template)

    for template in removable:
        code.remove(template)


def clean_section_text(section_text: str) -> str:
    text = remove_noise_markers(section_text)
    code = mwparserfromhell.parse(text)
    extracted_templates: list[dict] = []
    remove_templates_from_code(code, extracted_templates)
    text = code.strip_code(normalize=True, collapse=False).strip()
    text = re.sub(r"(?im)\bCategory\s*:[^\n]*", "", text)
    text = drop_non_content_lines(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = RE_RENDER_NOISE_WORDS.sub("", text)
    return finalize_clean_text(text)


def clean_page(obj: dict) -> dict:
    raw_text = obj["wikitext"]
    text = remove_noise_markers(raw_text)
    code = mwparserfromhell.parse(text)

    extracted_templates: list[dict] = []
    remove_templates_from_code(code, extracted_templates)

    structured_templates = [
        template
        for template in extracted_templates
        if template["kind"] in {"infobox", "quotes", "recipe"}
    ]

    sections_raw = split_sections(text)
    sections: list[dict] = []
    list_entries: list[dict] = []
    plain_section_chunks: list[str] = []

    for section in sections_raw:
        if is_noise_section_title(section.title):
            continue
        section_text = "\n".join(section.raw_lines).strip()
        cleaned_section_text = clean_section_text(section_text)
        if cleaned_section_text:
            sections.append(
                {
                    "level": section.level,
                    "title": section.title,
                    "text": cleaned_section_text,
                }
            )
            plain_section_chunks.append(cleaned_section_text)
            list_entries.extend(parse_list_entries(section.title, section.raw_lines))

    plain_text = code.strip_code(normalize=True, collapse=False).strip()
    plain_text = re.sub(r"(?im)\bCategory\s*:[^\n]*", "", plain_text)
    plain_text = drop_non_content_lines(plain_text)
    plain_text = re.sub(r"\n{3,}", "\n\n", plain_text)
    plain_text = re.sub(r"[ \t]+", " ", plain_text)
    plain_text = RE_RENDER_NOISE_WORDS.sub("", plain_text)
    plain_text = finalize_clean_text(plain_text)

    section_based_text = build_clean_text_from_sections(sections)
    if section_based_text:
        plain_text = section_based_text

    # Fallback if section-based assembly is unexpectedly empty.
    if not plain_text and plain_section_chunks:
        plain_text = "\n\n".join(plain_section_chunks)

    return {
        "pageid": obj["pageid"],
        "title": obj["title"],
        "revision_id": obj.get("revision_id"),
        "categories": obj.get("categories", []),
        "structured_templates": structured_templates,
        "sections": sections,
        "list_entries": list_entries,
        "clean_text": plain_text,
        "source": {
            "fetched_at": obj.get("fetched_at"),
            "is_redirect": obj.get("is_redirect", False),
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean DST wiki JSONL with mwparserfromhell")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Input JSONL path")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSONL path")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for a quick validation run",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise SystemExit(f"Input file not found: {input_path}")

    stats = Counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as source, output_path.open(
        "w", encoding="utf-8"
    ) as sink:
        for index, line in enumerate(source, start=1):
            if args.limit is not None and index > args.limit:
                break

            obj = json.loads(line)
            cleaned = clean_page(obj)
            sink.write(json.dumps(cleaned, ensure_ascii=False) + "\n")

            stats["pages"] += 1
            stats["templates"] += len(cleaned["structured_templates"])
            stats["sections"] += len(cleaned["sections"])
            stats["list_entries"] += len(cleaned["list_entries"])

    print("Done.")
    print(f"Pages: {stats['pages']}")
    print(f"Structured templates: {stats['templates']}")
    print(f"Sections: {stats['sections']}")
    print(f"List entries: {stats['list_entries']}")
    print(f"Output: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
