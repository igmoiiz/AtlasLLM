"""Dataset registry and source acquisition.

The ``pipeline.registry`` config section declares every source. Acquisition
streams a HuggingFace dataset split into an immutable raw cache:

    data/raw/<name>/
        records.jsonl   one JSON object per row: {"text": str}
        source.json     provenance: identifier, split, count, created

Re-running acquisition on an existing, matching cache yields the cache,
never a re-download. Downloads are bounded by ``max_documents`` so only the
documents actually used are ever transferred (DATA_PIPELINE.md: "must not
unnecessarily download data that will never be used").
"""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Iterable, Iterator


def enabled_sources(config: dict) -> list[dict]:
    """Return the enabled sources from ``pipeline.registry``."""
    sources = config["pipeline"]["registry"]
    enabled = [s for s in sources if s.get("enabled", True)]
    if not enabled:
        raise ValueError("pipeline.registry has no enabled sources")
    return enabled


def dataset_version_id(identifier: str, hf_split: str) -> str:
    """Stable short id for a (dataset, split) pair, used to detect cache reuse."""
    digest = hashlib.sha1(f"{identifier}:{hf_split}".encode("utf-8")).hexdigest()
    return digest[:12]


def _row_text(row: dict) -> str | None:
    """Extract plain text from a dataset row against the common field names.

    ``TEXT`` (uppercase) is the field name used by ``sedthh/gutenberg_english``;
    the rest cover the usual conventions. A registry entry does not need to
    declare its field because every source advertises one of these names.
    """
    for key in ("text", "TEXT", "content", "story"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def open_hf_stream(identifier: str, hf_split: str, config_name: str | None = None):
    """Open a HuggingFace dataset split as a lazy, resumable row stream.

    Lazy streaming keeps peak memory flat regardless of dataset size
    (DATA_PIPELINE.md: tokenize/acquire without loading the corpus into RAM).
    The returned ``IterableDataset`` exposes ``state_dict``/``load_state_dict``,
    which is what lets an interrupted acquisition resume at the next shard
    position instead of re-downloading everything before it.

    ``config_name`` selects a dataset configuration; ``wikimedia/wikipedia``
    needs one (``20231101.en``) because the default config does not exist.

    ``datasets`` is imported here, not at module scope: acquisition is the only
    part of the pipeline that needs the optional ``data`` extra, and tests or
    callers that feed rows directly must not require it.
    """
    from datasets import load_dataset

    if config_name:
        return load_dataset(identifier, config_name, split=hf_split, streaming=True)
    return load_dataset(identifier, split=hf_split, streaming=True)


def _cache_is_enough(
    prior: dict,
    identifier: str,
    hf_split: str,
    config_name: str | None,
    max_documents: int | None,
    max_chars: int | None,
) -> bool:
    """Whether a cached acquisition satisfies the caps now being requested.

    A cache built with a smaller budget looks valid by dataset name alone, which
    is how an old 200k-row FineWeb cache silently under-filled a 558M-token
    target. ``stopped_by`` records the cap that actually bound the previous
    acquisition, so a bigger request re-acquires instead of reusing short data.
    """
    if prior.get("identifier") != identifier or prior.get("hf_split") != hf_split:
        return False
    if prior.get("config_name") != config_name:
        return False
    if "stopped_by" not in prior:
        return True  # legacy cache; cannot prove it short, so keep old behaviour
    if prior["stopped_by"] == "end":
        return True  # the previous read reached the end of the split

    prior_chars = prior.get("max_chars")
    if max_chars is not None and (prior_chars is None or prior_chars < max_chars):
        return False
    prior_docs = prior.get("max_documents")
    if max_documents is not None and (prior_docs is None or prior_docs < max_documents):
        return False
    return True


def _read_progress(progress_path: Path, records_path: Path, source_path: Path, identity: dict) -> dict | None:
    """Resume point of an interrupted acquisition, or ``None`` to start fresh."""
    if source_path.is_file() or not (progress_path.is_file() and records_path.is_file()):
        return None
    try:
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"  [acquire] unreadable {progress_path} ({exc}); restarting the download")
        return None
    if any(progress.get(key) != value for key, value in identity.items()):
        return None  # progress belongs to a different dataset
    if records_path.stat().st_size < progress["bytes"]:
        raise ValueError(
            f"{records_path} is shorter ({records_path.stat().st_size} bytes) than its "
            f"checkpoint ({progress['bytes']} bytes); delete {progress_path} to restart"
        )
    return progress


def _write_progress(out, progress_path: Path, progress: dict) -> None:
    """Make the records written so far durable, then record how far they go."""
    out.flush()
    os.fsync(out.fileno())
    tmp = progress_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(progress))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(progress_path)


def acquire(
    identifier: str,
    hf_split: str,
    raw_dir: Path,
    source_name: str,
    max_documents: int | None = None,
    max_chars: int | None = None,
    config_name: str | None = None,
    rows: Iterable | None = None,
    progress_every: int = 5000,
) -> dict:
    """Stream a dataset split into the immutable raw cache.

    Args:
        identifier: HuggingFace dataset identifier (e.g. ``roneneldan/TinyStories``).
        hf_split: dataset split to stream (e.g. ``train``).
        raw_dir: destination directory (``data/raw/<name>``).
        source_name: registry name, recorded for provenance.
        max_documents: bounded download cap in rows.
        max_chars: bounded download cap in characters. This is the cap that
            matters for a token budget: documents vary in size by orders of
            magnitude across sources, so a row cap alone either over-downloads
            or stops short.
        config_name: HuggingFace dataset configuration (``wikimedia/wikipedia``
            requires one).
        rows: optional pre-built row source (tests inject synthetic rows
            here): text strings or row dicts. A source with
            ``state_dict``/``load_state_dict`` resumes from its saved position;
            any other source is replayed and the already-saved rows skipped.
        progress_every: documents between durable progress checkpoints.

    Resumability: every ``progress_every`` documents the records file is
    fsynced and ``progress.json`` records the document count, byte length and
    stream position. A rerun after an interruption truncates the records file
    to that length and continues, so a power cut costs at most
    ``progress_every`` documents instead of the whole download.

    Returns:
        Summary dict: ``status`` (acquired|cached), ``documents``, ``source``.
    """
    raw_dir = Path(raw_dir)
    records_path = raw_dir / "records.jsonl"
    source_path = raw_dir / "source.json"
    progress_path = raw_dir / "progress.json"

    if records_path.is_file() and source_path.is_file():
        prior = json.loads(source_path.read_text(encoding="utf-8"))
        if _cache_is_enough(prior, identifier, hf_split, config_name, max_documents, max_chars):
            return {"status": "cached", "documents": prior["documents"], "source": prior}

    stream = rows if rows is not None else open_hf_stream(identifier, hf_split, config_name)
    identity = {"identifier": identifier, "hf_split": hf_split, "config_name": config_name}
    progress = _read_progress(progress_path, records_path, source_path, identity)

    raw_dir.mkdir(parents=True, exist_ok=True)
    if progress is None:
        # A fresh read rewrites records.jsonl; an old source.json left beside a
        # half-written file would make the next run trust it as complete.
        source_path.unlink(missing_ok=True)
    count = chars = written_bytes = 0
    skip = 0
    if progress is not None:
        count, chars, written_bytes = progress["documents"], progress["chars"], progress["bytes"]
        if progress.get("state") is not None and hasattr(stream, "load_state_dict"):
            stream.load_state_dict(progress["state"])
        else:
            skip = count  # stateless stream: replay and discard what is on disk
        print(f"  [acquire] {source_name}: resuming after {count:,} documents")

    # Caps are enforced here, not in the stream, so ``stopped_by`` can say
    # which one bound the cache. A cap inside the stream would make an
    # exhausted stream and a capped stream indistinguishable.
    stopped_by = "end"
    with open(records_path, "r+b" if progress is not None else "wb") as out:
        # Drop anything past the last checkpoint: a cut can leave a half line.
        out.truncate(written_bytes)
        out.seek(written_bytes)
        for row in stream:
            text = row if isinstance(row, str) else _row_text(row)
            if text is None:
                continue
            if skip:
                skip -= 1
                continue
            if max_documents is not None and count >= max_documents:
                stopped_by = "documents"
                break
            if max_chars is not None and chars >= max_chars:
                stopped_by = "chars"
                break
            line = (json.dumps({"text": text}, ensure_ascii=False) + "\n").encode("utf-8")
            out.write(line)
            written_bytes += len(line)
            count += 1
            chars += len(text)
            if count % progress_every == 0:
                _write_progress(out, progress_path, {
                    **identity, "documents": count, "chars": chars, "bytes": written_bytes,
                    "state": stream.state_dict() if hasattr(stream, "state_dict") else None,
                })

    if count == 0:
        raise ValueError(f"Source {identifier} ({hf_split}) produced no usable rows")

    info = {
        "identifier": identifier,
        "hf_split": hf_split,
        "config_name": config_name,
        "source": source_name,
        "documents": count,
        "chars": chars,
        "max_documents": max_documents,
        "max_chars": max_chars,
        "stopped_by": stopped_by,
        "version_id": dataset_version_id(identifier, hf_split),
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "raw_file": str(records_path),
    }
    source_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    # source.json is the completion marker; the progress file is now stale.
    progress_path.unlink(missing_ok=True)

    return {"status": "acquired", "documents": count, "source": info}


def iter_raw_rows(raw_dir: Path) -> Iterator[dict]:
    """Yield cached raw records as dicts."""
    records_path = Path(raw_dir) / "records.jsonl"
    with open(records_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
