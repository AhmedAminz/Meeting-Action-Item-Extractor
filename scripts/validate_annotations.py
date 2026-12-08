"""Validate meeting action-item annotation JSON files against schema and transcripts."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

ACTION_ID_RE = re.compile(r"^A\d{3,}$")
UTTERANCE_ID_RE = re.compile(r"^U\d{4,}$")


class EvidenceItem(BaseModel):
    """Utterance-level reference grounding an annotated action item."""

    model_config = ConfigDict(extra="forbid")

    utterance_id: str = Field(min_length=1)
    speaker_id: str = Field(min_length=1)
    da_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_utterance_id(self) -> EvidenceItem:
        if not UTTERANCE_ID_RE.match(self.utterance_id):
            raise ValueError(f"Invalid utterance_id format: {self.utterance_id!r}")
        return self


class Assignee(BaseModel):
    """Structured assignee attribution matching annotation_schema.json."""

    model_config = ConfigDict(extra="forbid")

    participant_ids: list[str]
    global_ids: list[str]
    roles: list[str]
    names: list[str]
    type: Literal["INDIVIDUAL", "GROUP", "UNKNOWN"]
    status: Literal["EXPLICIT", "INFERRED", "UNKNOWN"]

    @model_validator(mode="after")
    def validate_consistency(self) -> Assignee:
        if len(self.participant_ids) != len(set(self.participant_ids)):
            raise ValueError("assignee.participant_ids must not contain duplicates")
        if len(self.global_ids) != len(set(self.global_ids)):
            raise ValueError("assignee.global_ids must not contain duplicates")

        if self.type == "UNKNOWN" or self.status == "UNKNOWN":
            if self.type != "UNKNOWN" or self.status != "UNKNOWN":
                raise ValueError("assignee.type and assignee.status must both be UNKNOWN")
            if any([self.participant_ids, self.global_ids, self.roles, self.names]):
                raise ValueError("UNKNOWN assignee must have empty participant/global/role/name lists")
            return self

        if self.type == "INDIVIDUAL" and len(self.participant_ids) != 1:
            raise ValueError("INDIVIDUAL assignee must have exactly 1 participant_id")
        if self.type == "GROUP" and len(self.participant_ids) < 2:
            raise ValueError("GROUP assignee must have at least 2 participant_ids")
        if self.global_ids and len(self.global_ids) != len(self.participant_ids):
            raise ValueError("assignee.global_ids length must match participant_ids when provided")
        if self.roles and len(self.roles) != len(self.participant_ids):
            raise ValueError("assignee.roles length must match participant_ids when provided")
        return self


class Deadline(BaseModel):
    """Deadline span and optional ISO date normalization."""

    model_config = ConfigDict(extra="forbid")

    raw_text: str | None
    normalized_date: str | None
    status: Literal["EXPLICIT", "INFERRED", "UNKNOWN"]

    @model_validator(mode="after")
    def validate_deadline(self) -> Deadline:
        if self.status == "UNKNOWN":
            if self.raw_text is not None or self.normalized_date is not None:
                raise ValueError("UNKNOWN deadline must have null raw_text and normalized_date")
            return self

        if not self.raw_text or not self.raw_text.strip():
            raise ValueError(f"{self.status} deadline requires non-empty raw_text")
        if self.normalized_date is not None:
            date.fromisoformat(self.normalized_date)
        return self


class ActionAnnotation(BaseModel):
    """Single action item or hard-negative NON_ACTION record."""

    model_config = ConfigDict(extra="forbid")

    action_id: str
    action_status: Literal["COMMITTED", "PROPOSED", "NON_ACTION"]
    task_text: str = Field(min_length=1)
    assignee: Assignee
    deadline: Deadline
    evidence: list[EvidenceItem] = Field(min_length=1)
    uncertainty_notes: str | None
    needs_review: bool

    @model_validator(mode="after")
    def validate_record(self) -> ActionAnnotation:
        if not ACTION_ID_RE.match(self.action_id):
            raise ValueError(f"Invalid action_id format: {self.action_id!r}")
        if not self.task_text.strip():
            raise ValueError("task_text must not be whitespace-only")
        if self.action_status == "NON_ACTION":
            if self.assignee.type != "UNKNOWN" or self.assignee.status != "UNKNOWN":
                raise ValueError("NON_ACTION item must have UNKNOWN assignee")
            if self.deadline.status != "UNKNOWN":
                raise ValueError("NON_ACTION item must have UNKNOWN deadline")
        return self


class MeetingAnnotationFile(BaseModel):
    """Top-level annotation file schema."""

    model_config = ConfigDict(extra="forbid")

    meeting_id: str = Field(min_length=1)
    annotations: list[ActionAnnotation]

    @model_validator(mode="after")
    def validate_unique_ids(self) -> MeetingAnnotationFile:
        seen: set[str] = set()
        for item in self.annotations:
            if item.action_id in seen:
                raise ValueError(f"Duplicate action_id: {item.action_id}")
            seen.add(item.action_id)
        return self


def check_against_transcript(doc: MeetingAnnotationFile, transcripts_dir: Path) -> list[str]:
    """Verify evidence IDs and participant IDs match the processed transcript."""
    tpath = transcripts_dir / f"{doc.meeting_id}.json"
    if not tpath.exists():
        return [f"Missing transcript file for cross-check: {tpath}"]

    transcript = json.loads(tpath.read_text(encoding="utf-8"))
    utterances = {u["utterance_id"]: u for u in transcript.get("utterances", [])}
    speakers = {u["speaker"] for u in utterances.values()}
    participants = {u["participant"] for u in utterances.values()}

    errors: list[str] = []
    for item in doc.annotations:
        for pid in item.assignee.participant_ids:
            if pid not in speakers:
                errors.append(f"{item.action_id}: assignee participant_id {pid!r} not in transcript")
        for gid in item.assignee.global_ids:
            if gid not in participants:
                errors.append(f"{item.action_id}: assignee global_id {gid!r} not in transcript")
        for ev in item.evidence:
            utt = utterances.get(ev.utterance_id)
            if utt is None:
                errors.append(f"{item.action_id}: evidence utterance_id {ev.utterance_id!r} not found")
                continue
            if ev.speaker_id != utt["speaker"]:
                errors.append(
                    f"{item.action_id}: {ev.utterance_id} speaker_id {ev.speaker_id!r} != {utt['speaker']!r}"
                )
            if ev.da_id is not None and ev.da_id != utt["da_id"]:
                errors.append(
                    f"{item.action_id}: {ev.utterance_id} da_id {ev.da_id!r} != {utt['da_id']!r}"
                )
    return errors


def collect_json_files(paths: list[Path]) -> list[Path]:
    """Expand files and directories into sorted annotation JSON paths."""
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.glob("*.json")))
        else:
            files.append(p)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate action-item annotation JSON files.")
    parser.add_argument("paths", nargs="+", type=Path, help="Annotation JSON file(s) or directory.")
    parser.add_argument(
        "--transcripts-dir",
        type=Path,
        default=Path("data/processed/transcripts"),
        help="Directory with normalized transcript JSONs for cross-checking.",
    )
    parser.add_argument("--skip-transcript-check", action="store_true", help="Skip transcript cross-checks.")
    args = parser.parse_args(argv)

    files = collect_json_files(args.paths)
    if not files:
        print("No JSON files found.", file=sys.stderr)
        return 1

    had_error = False
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            doc = MeetingAnnotationFile.model_validate(payload)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            print(f"FAIL {path}: {exc}", file=sys.stderr)
            had_error = True
            continue

        if path.stem != doc.meeting_id:
            print(f"WARN {path}: filename stem {path.stem!r} != meeting_id {doc.meeting_id!r}", file=sys.stderr)

        if not args.skip_transcript_check and args.transcripts_dir.exists():
            errs = check_against_transcript(doc, args.transcripts_dir)
            if errs:
                for err in errs:
                    print(f"FAIL {path}: {err}", file=sys.stderr)
                had_error = True
                continue

        print(f"OK   {path} ({len(doc.annotations)} records)")

    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
