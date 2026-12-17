from __future__ import annotations
from dataclasses import dataclass
from random import Random
from time import perf_counter_ns
from typing import Iterable
from tins import (MU, REPETITIONS, PublicKey, Signature, keygen, linear_rows, mask_width, matches_public, public_evaluation, sign, verify)

@dataclass(frozen=True)
class Solution:
    rank: int
    first_rank: int
    inconsistent: bool
    candidate: int | None
    row_xors: int


@dataclass(frozen=True)
class AttackResult:
    status: str
    witness: int | None
    rank: int
    first_rank: int
    equations: int
    signature_queries: int
    executions: int
    row_xors: int
    solve_ns: int
    @property
    def success(self) -> bool:
        return self.status == "recovered"


def solve_gf2(equations: Iterable[tuple[int, int]], bits: int, first_count: int = 0, basis_only: bool = False) -> Solution:
    if type(bits) is not int or bits <= 0 or first_count < 0:
        raise ValueError("invalid system dimension")
    basis: dict[int, tuple[int, int]] = {}
    row_xors = 0
    inconsistent = False
    first_rank = 0
    for i, (row, rhs) in enumerate(equations, 1):
        if type(row) is not int or not 0 <= row < (1 << bits) or rhs not in (0, 1):
            raise ValueError("invalid GF(2) equation")
        while row:
            pivot = row.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = (row, rhs)
                break
            other, value = basis[pivot]
            row ^= other
            rhs ^= value
            row_xors += 1
        if row == 0 and rhs:
            inconsistent = True
        if i == first_count:
            first_rank = len(basis)
    rank = len(basis)
    candidate = None
    if rank == bits and (not inconsistent or basis_only):
        candidate = 0
        for pivot in sorted(basis):
            row, rhs = basis[pivot]
            bit = rhs ^ ((row & candidate).bit_count() & 1)
            candidate |= bit << pivot
    return Solution(rank, first_rank, inconsistent, candidate, row_xors)


def projected_equations(pk: PublicKey, message: bytes, sig: Signature, assumed_width: int) -> list[tuple[int, int]]:
    if assumed_width not in (MU, pk.bits):
        raise ValueError("only the two educational mask models are supported")
    equations = []
    for repetition, p in enumerate(sig.p_mid):
        ev = public_evaluation(pk, message, sig.nonce, repetition)
        rows = linear_rows(ev)
        equations.extend((rows[i], (p >> i) & 1)
                         for i in range(assumed_width, pk.bits))
    return equations


def recover_many(pk: PublicKey, samples: Iterable[tuple[bytes, Signature]], expected_mode: str, *, force_narrow: bool = False, basis_only: bool = False) -> AttackResult:
    width = mask_width(pk.bits, expected_mode)
    if force_narrow:
        width = MU
    equations = []
    count = 0
    for message, sig in samples:
        if not verify(pk, message, sig, expected_mode):
            raise ValueError("invalid synthetic transcript or wrong mode")
        count += 1
        equations.extend(projected_equations(pk, message, sig, width))
    if count == 0:
        raise ValueError("at least one signature is required")
    start = perf_counter_ns()
    solved = solve_gf2(equations, pk.bits, pk.bits - width, basis_only)
    elapsed = perf_counter_ns() - start
    candidate = solved.candidate
    if candidate is not None:
        status = "recovered" if matches_public(pk, candidate) else "candidate_rejected"
    elif solved.inconsistent:
        status = "inconsistent"
    else:
        status = "underdetermined"
    return AttackResult(status, candidate if status == "recovered" else None, solved.rank, solved.first_rank, len(equations), count, count * REPETITIONS, solved.row_xors, elapsed)


def recover(pk: PublicKey, message: bytes, sig: Signature, expected_mode: str, *, force_narrow: bool = False, basis_only: bool = False) -> AttackResult:
    return recover_many(pk, [(message, sig)], expected_mode, force_narrow=force_narrow, basis_only=basis_only)


def main() -> None:
    rng = Random(20261211)  
    sk, pk = keygen(96, rng)
    message = b"synthetic course demonstration"
    vulnerable = sign(sk, message, "narrow", rng)
    fixed = sign(sk, message, "full", rng)
    for title, sig, mode, force, basis in (
        ("vulnerable", vulnerable, "narrow", False, False),
        ("fixed / correct projection", fixed, "full", False, False),
        ("fixed / old narrow assumption", fixed, "full", True, False),
        ("fixed / independent rows only", fixed, "full", True, True),
    ):
        result = recover(pk, message, sig, mode, force_narrow=force, basis_only=basis)
        print(f"{title}: verified={verify(pk, message, sig, mode)}, "
              f"status={result.status}, rank={result.rank}/{pk.bits}, "
              f"equations={result.equations}, signatures={result.signature_queries}, "
              f"executions={result.executions}")
        if result.success:
            print(f"  exact synthetic witness match: {result.witness == sk.witness}")


if __name__ == "__main__":
    main()
