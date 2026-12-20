"""Stage 8: a single permissioned, hash-chained ledger shared by all agents (Fig. 6).

Each block stores the SHA-256 hash of the previous block, so any later change to a record is
detectable. Records written by evaluators, approvers and verifiers must carry a valid Ed25519
signature from an agent registered in the permissioned registry.

The hash chain alone does not stop someone who can rewrite the store: they recompute the hashes. With
`Ledger(registry, sign_headers=True)` every block, of every type, is signed over its whole header (index, previous
hash, request id, type, author, time, payload), so

  * a rewritten record needs the key of its signer, and breaks the signature of every later block;
  * a vote cannot be replayed on another request or at another position;
  * AGGREGATE, DECISION and FINAL records are signed too, by the aggregator.

What a signature cannot show is that blocks are missing from the end. A `HeadAnchor` is kept outside the ledger by
a witness with its own key; `verify_anchor` compares the two. `path` writes each block to disk as it is added.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from .crypto import Registry, canonical, sha256

GENESIS = "0" * 64
SIGNED_TYPES = {"EVALUATION", "VOTE", "ATTESTATION", "DETECTOR_SWITCH", "DETECTOR_SUSPEND", "THRESHOLD_UPDATE"}


@dataclass
class Block:
    index: int
    timestamp: float
    prev_hash: str
    record_type: str
    request_id: str
    author: str
    payload: dict
    signature: Optional[str]
    hash: str
    signer: Optional[str] = None      # signed-header ledgers only: whose key signed the header

    def header(self) -> dict:
        h = {"index": self.index, "timestamp": self.timestamp, "prev_hash": self.prev_hash,
             "record_type": self.record_type, "request_id": self.request_id, "author": self.author,
             "payload": self.payload, "signature": self.signature}
        if self.signer is not None:
            h["signer"] = self.signer
        return h

    def signed_part(self) -> dict:
        return {k: v for k, v in self.header().items() if k != "signature"}


class LedgerError(Exception):
    pass


class Ledger:
    def __init__(self, registry: Registry, clock=time.time, sign_headers: bool = False,
                 path: Optional[str | os.PathLike] = None) -> None:
        self.registry = registry
        self.blocks: list[Block] = []
        self._clock = clock
        self.sign_headers = sign_headers
        self.path = Path(path) if path is not None else None
        if self.path is not None and self.path.exists() and self.path.stat().st_size:
            raise LedgerError(f"{self.path} already holds a ledger; open it with Ledger.load")

    @property
    def head(self) -> str:
        return self.blocks[-1].hash if self.blocks else GENESIS

    def append(self, record_type: str, request_id: str, author: str, payload: dict,
               signature: Optional[str] = None, signer=None) -> Block:
        """`signature` signs the payload (original form). In a signed-header ledger pass `signer`, the Identity whose
        key signs the whole header; records of SIGNED_TYPES must be signed by their author."""
        if self.sign_headers:
            return self._append_signed(record_type, request_id, author, payload, signer)
        if record_type in SIGNED_TYPES:
            if not self.registry.known(author):
                raise LedgerError(f"{author} is not a registered agent")
            if signature is None or not self.registry.verify(author, payload, signature):
                raise LedgerError(f"invalid signature on {record_type} from {author}")
        hdr = {"index": len(self.blocks), "timestamp": self._clock(), "prev_hash": self.head,
               "record_type": record_type, "request_id": request_id, "author": author,
               "payload": payload, "signature": signature}
        blk = Block(**hdr, hash=sha256(canonical(hdr)))
        return self._store(blk)

    def _append_signed(self, record_type, request_id, author, payload, signer) -> Block:
        if signer is None:
            raise LedgerError(f"{record_type} needs a signer: this ledger signs every header")
        if not self.registry.known(signer.agent_id):
            raise LedgerError(f"{signer.agent_id} is not a registered agent")
        if record_type in SIGNED_TYPES and signer.agent_id != author:
            raise LedgerError(f"{record_type} from {author} must be signed by its author")
        part = {"index": len(self.blocks), "timestamp": self._clock(), "prev_hash": self.head,
                "record_type": record_type, "request_id": request_id, "author": author, "payload": payload,
                "signer": signer.agent_id}
        sig = signer.sign(part)
        if not self.registry.verify(signer.agent_id, part, sig):
            raise LedgerError(f"invalid signature on {record_type} from {signer.agent_id}")
        blk = Block(**part, signature=sig, hash="")
        blk.hash = sha256(canonical(blk.header()))
        return self._store(blk)

    def _store(self, blk: Block) -> Block:
        if self.path is not None:
            with open(self.path, "ab") as f:
                f.write(canonical(dict(blk.header(), hash=blk.hash)) + b"\n")
                f.flush()
                os.fsync(f.fileno())
        self.blocks.append(blk)
        return blk

    @classmethod
    def load(cls, path, registry: Registry, clock=time.time, sign_headers: bool = False) -> "Ledger":
        """Read a stored ledger and verify it. Raises LedgerError when the chain or a signature does not hold."""
        led = cls(registry, clock, sign_headers)
        led.blocks = [Block(**json.loads(line)) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        ok, problems = led.verify_chain()
        if not ok:
            raise LedgerError("stored ledger does not verify: " + "; ".join(problems[:5]))
        led.path = Path(path)
        return led

    def verify_chain(self, start: int = 0) -> tuple[bool, list[str]]:
        """Recompute every hash and re-check every signature from block `start` on. Returns (ok, problems)."""
        problems = []
        prev = GENESIS if start == 0 else self.blocks[start - 1].hash
        for i, b in list(enumerate(self.blocks))[start:]:
            if b.index != i:
                problems.append(f"block {i}: index {b.index} out of order")
            if b.prev_hash != prev:
                problems.append(f"block {i}: prev_hash does not match block {i - 1}")
            if sha256(canonical(b.header())) != b.hash:
                problems.append(f"block {i}: content does not match its hash")
            if self.sign_headers:
                if b.signer is None or not self.registry.verify(b.signer, b.signed_part(), b.signature or ""):
                    problems.append(f"block {i}: header signature check failed for {b.signer or 'no signer'}")
                elif b.record_type in SIGNED_TYPES and b.signer != b.author:
                    problems.append(f"block {i}: {b.record_type} from {b.author} signed by {b.signer}")
            elif b.record_type in SIGNED_TYPES and not self.registry.verify(b.author, b.payload, b.signature or ""):
                problems.append(f"block {i}: signature check failed for {b.author}")
            prev = b.hash
        return (not problems, problems)

    def verify_new(self) -> tuple[bool, list[str]]:
        """Incremental check of blocks appended since the last successful call (used by verifiers per request).
        Use verify_chain() for a full audit of the whole history."""
        start = getattr(self, "_verified_upto", 0)
        ok, problems = self.verify_chain(start)
        if ok:
            self._verified_upto = len(self.blocks)
        return ok, problems

    def records(self, request_id: Optional[str] = None, record_type: Optional[str] = None) -> list[Block]:
        return [b for b in self.blocks
                if (request_id is None or b.request_id == request_id)
                and (record_type is None or b.record_type == record_type)]

    def count_by_type(self, request_id: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for b in self.records(request_id):
            out[b.record_type] = out.get(b.record_type, 0) + 1
        return out

    def export(self) -> list[dict]:
        return [dict(b.header(), hash=b.hash) for b in self.blocks]

    def extend_from(self, blocks: Iterable[Block]) -> None:   # used by tests to simulate replicas
        self.blocks = list(blocks)


class HeadAnchor:
    """Append-only list of (blocks, head hash) pairs kept outside the ledger and signed by a witness, for example in
    another organisation's store. Each entry names the hash of the entry before it."""

    def __init__(self, witness, registry: Registry, path: Optional[str | os.PathLike] = None, clock=time.time) -> None:
        self.witness, self.registry, self._clock = witness, registry, clock
        self.path = Path(path) if path is not None else None
        self.entries: list[dict] = ([json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines()]
                                    if self.path is not None and self.path.exists() else [])

    def publish(self, ledger: Ledger) -> dict:
        part = {"blocks": len(ledger.blocks), "head": ledger.head, "timestamp": self._clock(),
                "prev": sha256(canonical(self.entries[-1])) if self.entries else GENESIS,
                "witness": self.witness.agent_id}
        entry = {**part, "signature": self.witness.sign(part)}
        if self.path is not None:
            with open(self.path, "ab") as f:
                f.write(canonical(entry) + b"\n")
        self.entries.append(entry)
        return entry

    def verify(self, ledger: Ledger) -> tuple[bool, list[str]]:
        """Every published head must still be in the ledger, at its position."""
        problems, prev = [], GENESIS
        for i, e in enumerate(self.entries):
            part = {k: v for k, v in e.items() if k != "signature"}
            if e["prev"] != prev:
                problems.append(f"anchor {i}: does not follow anchor {i - 1}")
            if not self.registry.verify(e["witness"], part, e["signature"]):
                problems.append(f"anchor {i}: signature check failed")
            if e["blocks"] > len(ledger.blocks):
                problems.append(f"anchor {i}: {e['blocks']} blocks published, {len(ledger.blocks)} present")
            elif e["blocks"] and ledger.blocks[e["blocks"] - 1].hash != e["head"]:
                problems.append(f"anchor {i}: block {e['blocks'] - 1} is not the published one")
            prev = sha256(canonical(e))
        return (not problems, problems)
