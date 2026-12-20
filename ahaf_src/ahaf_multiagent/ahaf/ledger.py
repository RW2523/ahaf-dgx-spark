"""Stage 8: a single permissioned, hash-chained ledger shared by all agents (Fig. 6).

Each block stores the SHA-256 hash of the previous block, so any later change to a record is
detectable. Records written by evaluators, approvers and verifiers must carry a valid Ed25519
signature from an agent registered in the permissioned registry.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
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

    def header(self) -> dict:
        return {"index": self.index, "timestamp": self.timestamp, "prev_hash": self.prev_hash,
                "record_type": self.record_type, "request_id": self.request_id, "author": self.author,
                "payload": self.payload, "signature": self.signature}


class LedgerError(Exception):
    pass


class Ledger:
    def __init__(self, registry: Registry, clock=time.time) -> None:
        self.registry = registry
        self.blocks: list[Block] = []
        self._clock = clock

    @property
    def head(self) -> str:
        return self.blocks[-1].hash if self.blocks else GENESIS

    def append(self, record_type: str, request_id: str, author: str, payload: dict,
               signature: Optional[str] = None) -> Block:
        if record_type in SIGNED_TYPES:
            if not self.registry.known(author):
                raise LedgerError(f"{author} is not a registered agent")
            if signature is None or not self.registry.verify(author, payload, signature):
                raise LedgerError(f"invalid signature on {record_type} from {author}")
        hdr = {"index": len(self.blocks), "timestamp": self._clock(), "prev_hash": self.head,
               "record_type": record_type, "request_id": request_id, "author": author,
               "payload": payload, "signature": signature}
        blk = Block(**hdr, hash=sha256(canonical(hdr)))
        self.blocks.append(blk)
        return blk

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
            if b.record_type in SIGNED_TYPES and not self.registry.verify(b.author, b.payload, b.signature or ""):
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
