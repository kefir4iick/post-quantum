from collections import Counter
from dataclasses import replace
from random import Random
import unittest
from attack import recover, recover_many, solve_gf2
from tins import (MU, SIZES, REPETITIONS, SecretKey, PublicEvaluation, bilinear_value, keygen, linear_rows, linear_value, matches_public, parity, public_evaluation, public_from_secret, sign, verify)

TRIALS = 100 


class TestLinearAlgebra(unittest.TestCase):
    def test_unique_zero_and_nonzero(self):
        for expected in range(8):
            rows = [0b110, 0b011, 0b001, 0b101]
            equations = [(row, parity(row & expected)) for row in rows]
            solved = solve_gf2(equations, 3, first_count=2)
            self.assertEqual(solved.rank, 3)
            self.assertEqual(solved.first_rank, 2)
            self.assertEqual(solved.candidate, expected)
            self.assertFalse(solved.inconsistent)

    def test_rank_deficient_empty_and_contradictory(self):
        cases = [([], 0, False), ([(3, 1), (3, 1)], 1, False), ([(0, 1)], 0, True), ([(1, 0), (1, 1)], 1, True)]
        for equations, rank, inconsistent in cases:
            with self.subTest(equations=equations):
                solved = solve_gf2(equations, 3)
                self.assertEqual(solved.rank, rank)
                self.assertEqual(solved.inconsistent, inconsistent)
                self.assertIsNone(solved.candidate)

    def test_invalid_equation(self):
        for equations in ([(8, 0)], [(-1, 0)], [(1, 2)]):
            with self.assertRaises(ValueError):
                solve_gf2(equations, 3)

    def test_bilinear_cancellation_manual_example(self):
        ev = PublicEvaluation(0b1011, 0b0001, (0b1100,))
        s = 0b0011
        self.assertEqual(bilinear_value(s, s, ev), 0)
        self.assertEqual(bilinear_value(s, ev.evaluation ^ s, ev), 1)
        self.assertEqual(linear_rows(ev), (0b1101,))
        self.assertEqual(linear_value(linear_rows(ev), s), 1)

    def test_bilinear_cancellation_and_narrow_projection(self):
        rng = Random(19)
        for d in SIZES:
            sk, pk = keygen(d, rng)
            msg = b"invariant"
            nonce = rng.getrandbits(128).to_bytes(16, "big")
            for repetition in range(REPETITIONS):
                ev = public_evaluation(pk, msg, nonce, repetition)
                rows = linear_rows(ev)
                self.assertEqual(parity(ev.anchor & ev.evaluation), 1)
                self.assertTrue(all(parity(row & ev.evaluation) == 0 for row in rows))
                for s in [0, (1 << d) - 1, sk.witness] + [rng.getrandbits(d) for _ in range(12)]:
                    self.assertEqual(bilinear_value(s, s, ev), 0)
                    b = bilinear_value(s, ev.evaluation ^ s, ev)
                    self.assertEqual(b, linear_value(rows, s))
                    for mask in (0, (1 << MU) - 1, rng.getrandbits(MU)):
                        self.assertEqual((b ^ mask) >> MU, b >> MU)

    def test_full_mask_uniformity_exhaustive_4bit(self):
        expected = Counter({i: 1 for i in range(16)})
        for value in range(16):
            self.assertEqual(Counter(value ^ mask for mask in range(16)), expected)
        joint_expected = Counter({(x, y): 1 for x in range(4) for y in range(4)})
        for x in range(4):
            for y in range(4):
                self.assertEqual(Counter((x ^ a, y ^ b) for a in range(4) for b in range(4)), joint_expected)


class TestSyntheticScheme(unittest.TestCase):
    def test_key_and_mode_validation(self):
        with self.assertRaises(ValueError):
            keygen(276)  
        with self.assertRaises(ValueError):
            public_from_secret(SecretKey(48, 1 << 48))
        sk, _ = keygen(48, Random(8))
        with self.assertRaises(ValueError):
            sign(sk, b"test", "unknown")

    def test_zero_witness_is_not_false_failure(self):
        sk = SecretKey(48, 0)
        pk = public_from_secret(sk)
        sig = sign(sk, b"zero witness", "narrow", Random(123))
        result = recover(pk, b"zero witness", sig, "narrow")
        self.assertTrue(result.success)
        self.assertEqual(result.witness, 0)
        self.assertTrue(matches_public(pk, 0))

    def test_random_key_recovery_and_fix_100_per_size(self):
        for d in SIZES:
            rng = Random(8200 + d)
            vulnerable_success = fixed_success = forced_success = 0
            queries = 0
            for i in range(TRIALS):
                sk, pk = keygen(d, rng)
                msg = f"synthetic case {d}/{i}".encode()
                original = sign(sk, msg, "narrow", rng)
                corrected = sign(sk, msg, "full", rng)
                self.assertTrue(verify(pk, msg, original, "narrow"))
                self.assertTrue(verify(pk, msg, corrected, "full"))
                a = recover(pk, msg, original, "narrow")
                b = recover(pk, msg, corrected, "full")
                c = recover(pk, msg, corrected, "full", force_narrow=True)
                vulnerable_success += a.success
                fixed_success += b.success
                forced_success += c.success
                self.assertEqual(a.witness, sk.witness)
                self.assertEqual(a.rank, d)
                self.assertEqual(a.equations, REPETITIONS * (d - MU))
                self.assertEqual(a.executions, REPETITIONS)
                self.assertEqual(b.rank, 0)
                self.assertEqual(b.equations, 0)
                self.assertEqual(b.status, "underdetermined")
                self.assertEqual(c.equations, REPETITIONS * (d - MU))
                self.assertFalse(c.success)
                queries += a.signature_queries
            self.assertEqual(vulnerable_success, TRIALS)
            self.assertEqual(fixed_success, 0)
            self.assertEqual(forced_success, 0)
            self.assertEqual(queries / TRIALS, 1)
            print(f"\n  d={d}: vulnerable {vulnerable_success}/{TRIALS}; "
                  f"fixed {fixed_success}/{TRIALS}; forced {forced_success}/{TRIALS}; "
                  f"mean signature queries={queries/TRIALS:.1f}", flush=True)

    def test_bonus_adaptive_three_signatures_and_independent_rows(self):
        for d in SIZES:
            rng = Random(507 + d)
            for trial in range(12):
                sk, pk = keygen(d, rng)
                samples = []
                for i in range(3):
                    msg = f"adaptive {trial}/{i}".encode()
                    samples.append((msg, sign(sk, msg, "full", rng)))
                self.assertEqual(len({sig.nonce for _, sig in samples}), 3)
                normal = recover_many(pk, samples, "full")
                forced = recover_many(pk, samples, "full", force_narrow=True)
                basis = recover_many(pk, samples, "full", force_narrow=True, basis_only=True)
                self.assertEqual(normal.rank, 0)
                self.assertEqual(forced.signature_queries, 3)
                self.assertEqual(forced.executions, 6)
                self.assertEqual(forced.equations, 6 * (d - MU))
                self.assertEqual(forced.status, "inconsistent")
                self.assertEqual(basis.rank, d)
                self.assertEqual(basis.status, "candidate_rejected")
                self.assertFalse(basis.success)

    def test_public_verification_negative_and_downgrade(self):
        rng = Random(733)
        for d in SIZES:
            sk, pk = keygen(d, rng)
            _, other_pk = keygen(d, rng)
            for mode in ("narrow", "full"):
                msg = b""
                sig = sign(sk, msg, mode, rng)
                self.assertTrue(verify(pk, msg, sig, mode))
                self.assertFalse(verify(pk, b"different", sig, mode))
                self.assertFalse(verify(other_pk, msg, sig, mode))
                other_mode = "narrow" if mode == "full" else "full"
                self.assertFalse(verify(pk, msg, sig, other_mode))
                variants = (
                    replace(sig, tag=bytes([sig.tag[0] ^ 1]) + sig.tag[1:]),
                    replace(sig, nonce=bytes([sig.nonce[0] ^ 1]) + sig.nonce[1:]),
                    replace(sig, p_mid=(sig.p_mid[0] ^ 1, sig.p_mid[1])),
                    replace(sig, p_mid=(sig.p_mid[0] ^ (1 << (d - 1)), sig.p_mid[1])),
                    replace(sig, p_mid=(sig.p_mid[0],)),
                    replace(sig, p_mid=(-1, 0)),
                    replace(sig, p_mid=(1 << d, 0)),
                    replace(sig, p_mid=(True, 0)),
                    replace(sig, nonce=b""), replace(sig, tag=b""),
                    replace(sig, mode=other_mode),
                )
                for bad in variants:
                    self.assertFalse(verify(pk, msg, bad, mode))
                self.assertFalse(verify(pk, msg, variants[-1], other_mode))
                with self.assertRaises(ValueError):
                    recover(pk, msg, variants[0], mode)
            with self.assertRaises(ValueError):
                recover_many(pk, [], "full")


if __name__ == "__main__":
    unittest.main(verbosity=2)
