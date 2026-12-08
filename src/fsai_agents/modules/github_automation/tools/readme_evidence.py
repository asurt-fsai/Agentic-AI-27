"""Load the explicitly selected inputs for a module README draft."""

import ntpath
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
EvidenceKind = Literal["source", "launch", "config", "message_definition", "readme", "handover"]


class RepositoryFile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    kind: Literal["source", "launch", "config", "message_definition", "readme"]
    path: Text


class Handover(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    path: Text
    owner_reviewed: bool


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    module: Text
    scope: Text
    checkout: Text
    handover: Handover | None = None
    evidence: list[RepositoryFile] = Field(min_length=1)


@dataclass(frozen=True)
class Evidence:
    id: str
    kind: EvidenceKind
    path: str
    text: str


_PRIVATE_NAMES = {
    ".aws",
    ".docker",
    ".git",
    ".kube",
    ".netrc",
    "_netrc",
    ".npmrc",
    ".pypirc",
    ".ssh",
    "authorized_keys",
    "kubeconfig",
    "passwd",
    "htpasswd",
    ".htpasswd",
}
_PRIVATE_SUFFIXES = {".jks", ".key", ".kdbx", ".p12", ".pem", ".pfx", ".ppk"}


def _check_evidence_path(path: Path) -> None:
    for part in path.parts:
        name = part.casefold().rstrip(" .")
        reserved = (
            ntpath.isreserved(part)
            if hasattr(ntpath, "isreserved")
            else PureWindowsPath(part).is_reserved()
        )
        if (
            name.startswith((".env", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"))
            or name in _PRIVATE_NAMES
            or any(word in name for word in ("credential", "secret", "private_key", "private-key"))
            or Path(name).suffix in _PRIVATE_SUFFIXES
            or ":" in part
            or reserved
        ):
            raise ValueError(f"Environment or credential paths cannot be used as evidence: {path}")


def _read_text(path: Path, label: str) -> str:
    try:
        if not path.is_file():
            raise OSError("expected an existing regular file")
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Cannot read {label} at {path}: {exc}") from exc


def _resolve_evidence(path: Path, base: Path) -> Path:
    # Check both the listed path and the resolved target, including symlinks.
    _check_evidence_path(path.relative_to(path.anchor) if path.anchor else path)
    try:
        resolved = (base / path).resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Cannot resolve evidence path {path}: {exc}") from exc
    _check_evidence_path(resolved.relative_to(resolved.anchor))
    return resolved


def read_evidence(manifest_path: Path, *, trial: bool) -> tuple[Manifest, list[Evidence]]:
    try:
        manifest = Manifest.model_validate_json(_read_text(manifest_path, "manifest"))
    except ValidationError as exc:
        raise ValueError(f"Invalid manifest {manifest_path}: {exc}") from exc

    handover = manifest.handover
    if not trial and (handover is None or not handover.owner_reviewed):
        raise ValueError("Normal runs require a handover with owner_reviewed set to true.")

    manifest_dir = manifest_path.absolute().parent
    checkout = (manifest_dir / manifest.checkout).resolve()
    if not checkout.is_dir():
        raise ValueError(f"Target checkout is missing or unreadable: {checkout}")

    evidence = []
    for index, entry in enumerate(manifest.evidence, start=1):
        relative = Path(entry.path)
        windows_path = PureWindowsPath(entry.path)
        if relative.anchor or windows_path.anchor or ".." in windows_path.parts:
            raise ValueError(f"Repository evidence must be relative to the checkout: {entry.path}")
        path = _resolve_evidence(relative, checkout)
        if not path.is_relative_to(checkout):
            raise ValueError(f"Repository evidence resolves outside the checkout: {entry.path}")
        contents = _read_text(path, f"{entry.kind} evidence")
        evidence.append(Evidence(f"E{index}", entry.kind, relative.as_posix(), contents))

    if not trial and handover is not None:
        path = _resolve_evidence(Path(handover.path), manifest_dir)
        contents = _read_text(path, "owner-reviewed handover")
        if not contents.strip():
            raise ValueError(f"Owner-reviewed handover is empty: {path}")
        evidence.append(Evidence(f"E{len(evidence) + 1}", "handover", path.name, contents))

    return manifest, evidence
