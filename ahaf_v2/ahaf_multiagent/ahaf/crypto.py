"""Ed25519 identities for agents. Every evaluator score, approver vote and verifier attestation is signed."""
from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey


def canonical(obj) -> bytes:
    """Deterministic JSON encoding used for hashing and signing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class Identity:
    agent_id: str
    role: str
    _key: Ed25519PrivateKey = field(default_factory=Ed25519PrivateKey.generate, repr=False)

    @property
    def public_key_b64(self) -> str:
        raw = self._key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        return base64.b64encode(raw).decode()

    def sign(self, payload) -> str:
        return base64.b64encode(self._key.sign(canonical(payload))).decode()


def _signer_process(conn) -> None:
    """Child process of ProcessIdentity: creates the key, answers signing requests, never sends the key out."""
    key = Ed25519PrivateKey.generate()
    conn.send(base64.b64encode(key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode())
    while True:
        try:
            data = conn.recv_bytes()
        except (EOFError, KeyboardInterrupt):
            return
        if not data:
            return
        conn.send(base64.b64encode(key.sign(data)).decode())


class ProcessIdentity:
    """An Identity whose private key lives in a process of its own. The caller can ask for signatures but cannot
    read the key, so code running in the pipeline cannot copy it. (It can still ask for a signature: separating
    the parties that run the agents remains a deployment decision.)"""

    def __init__(self, agent_id: str, role: str) -> None:
        import multiprocessing as mp
        self.agent_id, self.role = agent_id, role
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_signer_process, args=(child,), daemon=True)
        self._proc.start()
        child.close()
        self._public = self._conn.recv()

    @property
    def public_key_b64(self) -> str:
        return self._public

    def sign(self, payload) -> str:
        self._conn.send_bytes(canonical(payload))
        return self._conn.recv()

    def close(self) -> None:
        if self._proc.is_alive():
            self._conn.send_bytes(b"")
            self._proc.join(5)


class Registry:
    """Permissioned membership: only registered agents may write signed records to the ledger."""

    def __init__(self) -> None:
        self._keys: dict[str, tuple[str, Ed25519PublicKey]] = {}

    def register(self, ident: Identity) -> None:
        if ident.agent_id in self._keys:
            raise ValueError(f"duplicate agent id {ident.agent_id}")
        raw = base64.b64decode(ident.public_key_b64)
        self._keys[ident.agent_id] = (ident.role, Ed25519PublicKey.from_public_bytes(raw))

    def role(self, agent_id: str) -> str:
        return self._keys[agent_id][0]

    def known(self, agent_id: str) -> bool:
        return agent_id in self._keys

    def verify(self, agent_id: str, payload, signature_b64: str) -> bool:
        if agent_id not in self._keys:
            return False
        try:
            self._keys[agent_id][1].verify(base64.b64decode(signature_b64), canonical(payload))
            return True
        except (InvalidSignature, ValueError):
            return False
