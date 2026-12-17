from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256, shake_256
from hmac import compare_digest
from random import Random, SystemRandom
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (Ed25519PrivateKey, Ed25519PublicKey,)
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

SIZES = (48, 96, 192)  
MU = 12                 
REPETITIONS = 2        
MODES = ("narrow", "full")
DOMAIN = b"TINS-EDU-POSTCANCEL-v1\x00"


@dataclass(frozen=True)
class SecretKey:
    bits: int
    witness: int


@dataclass(frozen=True)
class PublicKey:
    bits: int
    auth_key: bytes


@dataclass(frozen=True)
class Signature:
    mode: str
    nonce: bytes
    p_mid: tuple[int, ...]
    tag: bytes


@dataclass(frozen=True)
class PublicEvaluation:
    evaluation: int
    anchor: int
    rows: tuple[int, ...]


def check_bits(bits: int) -> None:
    if type(bits) is not int or bits not in SIZES:
        raise ValueError(f"toy widths only: {SIZES}")


def mask_width(bits: int, mode: str) -> int:
    check_bits(bits)
    return MU if mode == "narrow" else bits


def parity(value: int) -> int:
    return value.bit_count() & 1


def _auth_private(sk: SecretKey) -> Ed25519PrivateKey:
    check_bits(sk.bits)
    if type(sk.witness) is not int or not 0 <= sk.witness < (1 << sk.bits):
        raise ValueError("witness outside the toy vector space")
    seed = sha256(DOMAIN + b"auth-key\x00" + sk.bits.to_bytes(2, "big") + sk.witness.to_bytes(sk.bits // 8, "big")).digest()
    return Ed25519PrivateKey.from_private_bytes(seed)


def public_from_secret(sk: SecretKey) -> PublicKey:
    raw = _auth_private(sk).public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return PublicKey(sk.bits, raw)


def keygen(bits: int, rng: Random | None = None) -> tuple[SecretKey, PublicKey]:
    check_bits(bits)
    rng = rng if rng is not None else SystemRandom()
    sk = SecretKey(bits, rng.getrandbits(bits))
    return sk, public_from_secret(sk)


def matches_public(pk: PublicKey, witness: int) -> bool:
    try:
        return compare_digest(public_from_secret(SecretKey(pk.bits, witness)).auth_key, pk.auth_key)
    except (TypeError, ValueError):
        return False


def public_evaluation(pk: PublicKey, message: bytes, nonce: bytes, repetition: int) -> PublicEvaluation:
    check_bits(pk.bits)
    if len(pk.auth_key) != 32 or len(nonce) != 16 or not 0 <= repetition < REPETITIONS:
        raise ValueError("malformed public context")
    width = pk.bits // 8
    material = (DOMAIN + b"eval\x00" + pk.bits.to_bytes(2, "big") + pk.auth_key + sha256(message).digest() + nonce + bytes([repetition]))
    data = shake_256(material).digest((pk.bits + 1) * width)
    e = int.from_bytes(data[:width], "big") or 1
    v = e & -e
    u = tuple(int.from_bytes(data[i:i + width], "big")
              for i in range(width, len(data), width))
    return PublicEvaluation(e, v, u)


def bilinear_value(s: int, t: int, ev: PublicEvaluation) -> int:
    vs, vt = parity(ev.anchor & s), parity(ev.anchor & t)
    result = 0
    for i, u in enumerate(ev.rows):
        b = (parity(u & s) & vt) ^ (vs & parity(u & t))
        result |= b << i
    return result


def linear_rows(ev: PublicEvaluation) -> tuple[int, ...]:
    return tuple(u ^ (ev.anchor if parity(u & ev.evaluation) else 0)
                 for u in ev.rows)


def linear_value(rows: tuple[int, ...], witness: int) -> int:
    return sum(parity(row & witness) << i for i, row in enumerate(rows))


def _auth_payload(pk: PublicKey, message: bytes, sig: Signature) -> bytes:
    width = pk.bits // 8
    return (DOMAIN + b"signature\x00" + pk.bits.to_bytes(2, "big") + pk.auth_key + bytes([MODES.index(sig.mode)]) + len(message).to_bytes(8, "big") + message + sig.nonce + b"".join(p.to_bytes(width, "big") for p in sig.p_mid))


def sign(sk: SecretKey, message: bytes, mode: str, rng: Random | None = None) -> Signature:
    width = mask_width(sk.bits, mode)
    rng = rng if rng is not None else SystemRandom()
    private = _auth_private(sk)
    pk = PublicKey(sk.bits, private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
    nonce = rng.getrandbits(128).to_bytes(16, "big")
    values = []
    for repetition in range(REPETITIONS):
        ev = public_evaluation(pk, message, nonce, repetition)
        base = ev.evaluation ^ sk.witness
        p = bilinear_value(sk.witness, base, ev)
        values.append(p ^ rng.getrandbits(width))
    unsigned = Signature(mode, nonce, tuple(values), b"")
    tag = private.sign(_auth_payload(pk, message, unsigned))
    return Signature(mode, nonce, tuple(values), tag)


def verify(pk: PublicKey, message: bytes, sig: Signature, expected_mode: str) -> bool:
    try:
        check_bits(pk.bits)
        if (expected_mode not in MODES or sig.mode != expected_mode
                or not isinstance(message, bytes)
                or not isinstance(pk.auth_key, bytes) or len(pk.auth_key) != 32
                or not isinstance(sig.nonce, bytes) or len(sig.nonce) != 16
                or not isinstance(sig.tag, bytes) or len(sig.tag) != 64
                or not isinstance(sig.p_mid, tuple) or len(sig.p_mid) != REPETITIONS
                or any(type(p) is not int or not 0 <= p < (1 << pk.bits) for p in sig.p_mid)):
            return False
        Ed25519PublicKey.from_public_bytes(pk.auth_key).verify(sig.tag, _auth_payload(pk, message, sig))
        return True
    except (InvalidSignature, AttributeError, TypeError, ValueError, OverflowError):
        return False
