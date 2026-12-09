"""Generate, validate, and render a module README proposal."""

import json
import re
from dataclasses import asdict
from importlib.resources import files
from typing import Annotated, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fsai_agents.modules.github_automation.tools.readme_evidence import Evidence, Manifest, Text


class ModelReply(Protocol):
    @property
    def content(self) -> str | list[str | dict]: ...


class ModelClient(Protocol):
    def invoke(self, messages: list[tuple[str, str]]) -> ModelReply: ...


class Interface(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    name: Text
    kind: Text
    type_or_format: Text | None
    peer: Text | None
    units: Text | None
    coordinate_frame: Text | None
    evidence: Annotated[list[Text], Field(min_length=1)]


class OpenQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    question: Text
    evidence: list[Text]


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    inputs: list[Interface]
    outputs: list[Interface]
    open_questions: list[OpenQuestion]


def generate_readme(
    manifest: Manifest, evidence: list[Evidence], model: ModelClient, *, trial: bool
) -> str:
    prompt = (
        files("fsai_agents.modules.github_automation")
        .joinpath("prompts", "readme_drafter.md")
        .read_text(encoding="utf-8")
    )
    payload = json.dumps(
        {
            "module": manifest.module,
            "scope": manifest.scope,
            "trial": trial,
            "evidence": [asdict(item) for item in evidence],
        },
        ensure_ascii=False,
    )
    try:
        content = model.invoke(
            [
                ("system", prompt),
                ("human", payload),
            ]
        ).content
    except Exception as exc:
        raise ValueError(f"README model request failed ({type(exc).__name__}).") from exc

    if isinstance(content, list):
        content = "".join(
            block if isinstance(block, str) else block["text"]
            for block in content
            if isinstance(block, str)
            or (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
        )
    if not isinstance(content, str):
        raise ValueError("The README model response must contain JSON text.")
    try:
        draft = Draft.model_validate_json(content)
    except ValidationError as exc:
        raise ValueError(f"Invalid README model response: {exc}") from exc

    paths = {item.id: item.path for item in evidence}
    for entry in [*draft.inputs, *draft.outputs, *draft.open_questions]:
        for reference in entry.evidence:
            if reference not in paths:
                raise ValueError(
                    f"Unknown evidence reference in README model response: {reference!r}"
                )
    return _render(draft, paths, trial=trial)


def _plain(value: str) -> str:
    return re.sub(r"([\\`*_{}\[\]<>~&])", r"\\\1", " ".join(value.split()))


def _code(value: str) -> str:
    value = " ".join(value.split())
    delimiter = "`" * (1 + max(map(len, re.findall(r"`+", value)), default=0))
    padding = " " if value.startswith("`") or value.endswith("`") else ""
    return f"{delimiter}{padding}{value}{padding}{delimiter}"


def _render(draft: Draft, paths: dict[str, str], *, trial: bool) -> str:
    def citations(references: list[str]) -> str:
        if not references:
            return ""
        return " — Evidence: " + ", ".join(_code(paths[ref]) for ref in dict.fromkeys(references))

    lines = []
    if trial:
        lines.extend(["> **Trial draft** — Repository evidence only. Owner handover pending.", ""])

    sections = [
        ("What it receives", "Producer", draft.inputs),
        ("What it produces", "Consumer", draft.outputs),
    ]
    for heading, peer_label, entries in sections:
        lines.extend([f"## {heading}", ""])
        for entry in entries:
            fields = [_code(entry.name), _plain(entry.kind)]
            if entry.type_or_format:
                fields.append(f"Type or format: {_code(entry.type_or_format)}")
            details = [
                (peer_label, entry.peer),
                ("Units", entry.units),
                ("Frame", entry.coordinate_frame),
            ]
            fields.extend(f"{label}: {_plain(value)}" for label, value in details if value)
            lines.append("- " + " · ".join(fields) + citations(entry.evidence))
        if not entries:
            lines.append("No interfaces identified in the supplied evidence.")
        lines.append("")

    lines.extend(["## Open questions", ""])
    for question in draft.open_questions:
        lines.append(f"- {_plain(question.question)}{citations(question.evidence)}")
    if not draft.open_questions:
        lines.append("No open questions identified in the supplied evidence.")
    return "\n".join(lines) + "\n"
