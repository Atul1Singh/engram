"""Validated, indexed LongMemEval histories; annotations never enter ingestion."""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.lifecycle.ledger import atomic, digest

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data/longmemeval"
REPOSITORY = "xiaowu0162/longmemeval-cleaned"
FILENAME = "longmemeval_s_cleaned.json"
TYPES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "temporal-reasoning",
    "knowledge-update",
    "multi-session",
)


def date(value):
    try:
        parsed = datetime.strptime(value, "%Y/%m/%d (%a) %H:%M")
    except ValueError:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (
        parsed.replace(tzinfo=timezone.utc)
        if parsed.tzinfo is None
        else parsed.astimezone(timezone.utc)
    )


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def instances(path):
    """Incrementally decode the top-level array, retaining one history at a time."""
    decoder = json.JSONDecoder()
    with Path(path).open(encoding="utf-8") as stream:
        buffer = ""
        ended = False

        def fill():
            nonlocal buffer, ended
            block = stream.read(65536)
            buffer += block
            ended = not block

        fill()
        buffer = buffer.lstrip()
        if not buffer.startswith("["):
            raise ValueError("Dataset must be a JSON array")
        buffer = buffer[1:]
        first = True
        while True:
            buffer = buffer.lstrip()
            while not buffer and not ended:
                fill()
                buffer = buffer.lstrip()
            if buffer.startswith("]"):
                if not first:
                    raise ValueError("Trailing comma in dataset")
                rest = buffer[1:] + stream.read()
                if rest.strip():
                    raise ValueError("Trailing dataset content")
                return
            while True:
                try:
                    value, end = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError:
                    if ended:
                        raise ValueError("Truncated or invalid dataset") from None
                    fill()
            yield value
            buffer = buffer[end:].lstrip()
            while not buffer and not ended:
                fill()
                buffer = buffer.lstrip()
            if buffer.startswith("]"):
                rest = buffer[1:] + stream.read()
                if rest.strip():
                    raise ValueError("Trailing dataset content")
                return
            if not buffer.startswith(","):
                raise ValueError("Expected dataset separator")
            buffer = buffer[1:]
            first = False


def validate(raw):
    qid = raw["question_id"]
    if not isinstance(qid, str) or not qid or raw["question_type"] not in TYPES:
        raise ValueError("Invalid question identity/type")
    if not isinstance(raw["question"], str) or not raw["question"].strip() or "answer" not in raw:
        raise ValueError("Missing question or answer")
    date(raw["question_date"])
    ids, dates, sessions = (
        raw[k] for k in ("haystack_session_ids", "haystack_dates", "haystack_sessions")
    )
    if not ids or len(ids) != len(dates) or len(ids) != len(sessions):
        raise ValueError("Unaligned history sessions")
    if any(not isinstance(sid, str) or not sid for sid in ids):
        raise ValueError("Invalid session identity")
    for timestamp, turns in zip(dates, sessions, strict=True):
        date(timestamp)
        if not isinstance(turns, list) or not turns:
            raise ValueError("Empty/invalid history session")
        for turn in turns:
            if turn.get("role") not in {"user", "assistant"} or not isinstance(
                turn.get("content"), str
            ):
                raise ValueError("Invalid history message")
    if not set(raw["answer_session_ids"]).issubset(ids):
        raise ValueError("Unknown evidence session")
    return raw


def diagnostics(raw):
    """Released histories can repeat IDs and contain sessions after question time."""
    ids = raw["haystack_session_ids"]
    return {
        "duplicate_session_occurrences": len(ids) - len(set(ids)),
        "sessions_after_question_date": sum(
            date(value) > date(raw["question_date"]) for value in raw["haystack_dates"]
        ),
    }


@dataclass(frozen=True)
class Message:
    session: int
    index: int
    role: str
    text: str
    timestamp: str
    raw_timestamp: str
    original_session_id: str

    @property
    def dia_id(self):
        return f"s{self.session}:t{self.index}"

    @property
    def content(self):
        return f"[{self.raw_timestamp}] {self.text}"


@dataclass
class History:
    raw: dict

    @property
    def id(self):
        return "lme-" + hashlib.sha256(self.raw["question_id"].encode()).hexdigest()[:32]

    @property
    def ordered_sessions(self):
        raw = self.raw
        return sorted(
            enumerate(
                zip(
                    raw["haystack_session_ids"],
                    raw["haystack_dates"],
                    raw["haystack_sessions"],
                    strict=True,
                )
            ),
            key=lambda item: (date(item[1][1]), item[0]),
        )

    @property
    def turns(self):
        return [
            Message(
                s, i, turn["role"], turn["content"], date(timestamp).isoformat(), timestamp, sid
            )
            for s, (_, (sid, timestamp, turns)) in enumerate(self.ordered_sessions, 1)
            for i, turn in enumerate(turns)
        ]

    @property
    def sessions(self):
        return list(range(1, len(self.raw["haystack_sessions"]) + 1))

    @property
    def abstention(self):
        return "_abs" in self.raw["question_id"]  # Matches the pinned evaluator.

    @property
    def submitted_query(self):
        return f"Question date: {self.raw['question_date']}\n\n{self.raw['question']}"


class Dataset:
    def __init__(self, directory=DEFAULT_DATA):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        self.catalog = self.manifest["questions"]
        if digest(self.catalog) != self.manifest["index_sha256"]:
            raise ValueError("Dataset index checksum mismatch")
        self.by_id = {row["id"]: row for row in self.catalog}
        if len(self.by_id) != len(self.catalog):
            raise ValueError("Duplicate indexed question identity")

    def get(self, identity):
        row = self.by_id[identity]
        path = self.directory / row["file"]
        if file_hash(path) != row["sha256"]:
            raise ValueError("Indexed history checksum mismatch")
        return History(validate(json.loads(path.read_text())))

    def select(self, profile, seed=42):
        if profile == "full":
            return [row["id"] for row in self.catalog]
        if profile == "focused":
            return self.focused_dev_sample()
        if profile not in {"pilot", "validation"}:
            raise ValueError("Unknown selection profile")
        size = 5 if profile == "pilot" else 10
        rng, selected = random.Random(seed), []
        for group in (*TYPES, "abstention"):
            pool = sorted(row["id"] for row in self.catalog if row["group"] == group)
            rng.shuffle(pool)
            if len(pool) < size:
                raise ValueError(f"Insufficient instances in {group}")
            selected.extend(pool[:size])
        return sorted(selected)

    def focused_dev_sample(self):
        if len(self.catalog) != 500:
            raise ValueError("Focused sampling requires the complete LongMemEval-S dataset")
        groups = (*TYPES, "abstention")
        pools = {
            group: sorted(row["id"] for row in self.catalog if row["group"] == group)
            for group in groups
        }
        quotas = {group: len(pool) // 5 for group, pool in pools.items()}
        remainder = 100 - sum(quotas.values())
        for group in sorted(groups, key=lambda key: -(len(pools[key]) % 5))[:remainder]:
            quotas[group] += 1
        if any(not 0 < quota <= len(pools[group]) for group, quota in quotas.items()):
            raise ValueError("Focused sampling requires the complete LongMemEval-S dataset")
        rng = random.Random(0)
        return sorted(rng.sample(pools[group], quotas[group])[0] for group in groups)


def prepare(directory=DEFAULT_DATA, *, source=None, revision=None, expected_sha256=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists():
        dataset = Dataset(directory)
        if source and file_hash(source) != dataset.manifest["dataset_sha256"]:
            raise ValueError("Dataset directory already contains a different release")
        if expected_sha256 and expected_sha256 != dataset.manifest["dataset_sha256"]:
            raise ValueError("Dataset checksum mismatch")
        return dataset.manifest
    if source is None:
        if revision is None:
            with urllib.request.urlopen(
                f"https://huggingface.co/api/datasets/{REPOSITORY}", timeout=60
            ) as response:
                revision = json.load(response)["sha"]
        source = directory / FILENAME
        temp = source.with_suffix(".download")
        urllib.request.urlretrieve(
            f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}/{FILENAME}", temp
        )
        temp.replace(source)
        atomic(directory / "download.json", {"revision": revision, "filename": FILENAME})
    elif revision is None and (directory / "download.json").exists():
        revision = json.loads((directory / "download.json").read_text())["revision"]
    checksum = file_hash(source)
    if expected_sha256 and checksum != expected_sha256:
        raise ValueError("Dataset checksum mismatch")
    questions, seen = [], set()
    for raw in instances(source):
        history = History(validate(raw))
        if raw["question_id"] in seen:
            raise ValueError("Duplicate question ID")
        seen.add(raw["question_id"])
        path = directory / "instances" / f"{history.id}.json"
        atomic(path, raw)
        questions.append(
            {
                "id": history.id,
                "question_id": raw["question_id"],
                "group": "abstention" if history.abstention else raw["question_type"],
                "file": str(path.relative_to(directory)),
                "sha256": file_hash(path),
                "messages": len(history.turns),
                "sessions": len(history.sessions),
                "diagnostics": diagnostics(raw),
            }
        )
    if len(questions) != 500:
        raise ValueError("Official cleaned S must contain 500 instances")
    value = {
        "schema_version": 1,
        "repository": REPOSITORY,
        "revision": revision,
        "dataset_sha256": checksum,
        "filename": FILENAME,
        "questions": questions,
    }
    value["index_sha256"] = digest(questions)
    atomic(directory / "manifest.json", value)
    return value
