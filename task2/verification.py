import argparse
from collections import Counter
from dataclasses import dataclass
import hmac
from itertools import product
import math
import platform
import random
import statistics
import time

import numpy as np

Q = 8380417
N = 256


@dataclass(frozen=True)
class Parameters:
    name: str
    k: int
    ell: int
    eta: int
    tau: int
    gamma1: int
    gamma2: int
    omega: int
    lam: int
    signature: int
    fips_attempts: float
    @property
    def beta(self):
        return self.eta * self.tau
PROFILES = (
    Parameters('ML-DSA-44', 4, 4, 2, 39, 2**17, (Q-1)//88, 80, 128, 2420, 4.25),
    Parameters('ML-DSA-65', 6, 5, 4, 49, 2**19, (Q-1)//32, 55, 192, 3309, 5.10),
    Parameters('ML-DSA-87', 8, 7, 2, 60, 2**19, (Q-1)//32, 75, 256, 4627, 3.85),
)


def probabilities(p):
    b, g1, g2 = p.beta, p.gamma1, p.gamma2
    d1, d2 = N*p.ell, N*p.k
    pz = ((2*(g1-b)-1)/(2*g1))**d1
    pr = (((Q-1)//(2*g2))*(2*(g2-b)-1)/Q)**d2
    exp_approx = math.exp(-d1*b/g1 - d2*b/g2)
    power_approx = (1-b/g1)**d1 * (1-b/g2)**d2
    return pz, pr, pz*pr, exp_approx, power_approx


def low_bits(values, gamma2):
    r = values % Q
    a = 2*gamma2
    r0 = r % a
    r0 = np.where(r0 > gamma2, r0-a, r0)
    return np.where(r-r0 == Q-1, r0-1, r0)


def check_formulas():
    g, b = 5, 2
    y_values = list(product(range(-g+1, g+1), repeat=2))
    target = set(product(range(-g+b+1, g-b), repeat=2))
    for shift in product(range(-b, b+1), repeat=2):
        accepted = Counter()
        for y in y_values:
            z = tuple(a+s for a, s in zip(y, shift))
            if max(map(abs, z)) < g-b:
                accepted[z] += 1
        assert accepted == Counter({z: 1 for z in target})
    print(f'toy translation: all {(2*b+1)**2} shifts, {len(target)} points each. pass')

    for p in PROFILES:
        g, b = p.gamma1, p.beta
        y = np.arange(-g+1, g+1, dtype=np.int32)
        for s in (-b, -b+1, 0, b-1, b):
            z = y+s
            accepted = z[np.abs(z) < g-b]
            assert len(accepted) == 2*(g-b)-1
            assert accepted[0] == -g+b+1 and accepted[-1] == g-b-1
        count = 0
        for start in range(0, Q, 200_000):
            r = np.arange(start, min(start+200_000, Q), dtype=np.int32)
            count += np.count_nonzero(np.abs(low_bits(r, p.gamma2)) < p.gamma2-b)
        assert count == ((Q-1)//(2*p.gamma2))*(2*(p.gamma2-b)-1)
        size = p.lam//4 + 32*p.ell*(1+(g-1).bit_length()) + p.omega+p.k
        assert size == p.signature
        assert (Q-1) % (2*p.gamma2) == 0 and 0 < b < min(g, p.gamma2)
        print(f'{p.name}: strict z count, LowBits count ({count}/{Q}), signature size. pass')


def simulate(p, trials, seed):
    rng = np.random.default_rng(seed)
    n1, n2 = N*p.ell, N*p.k
    b, g1, g2 = p.beta, p.gamma1, p.gamma2
    shift = rng.integers(-b, b+1, size=n1, dtype=np.int32)
    hits = np.zeros(3, dtype=np.int64)
    for offset in range(0, trials, 256):
        size = min(256, trials-offset)
        y = rng.integers(-g1+1, g1+1, size=(size, n1), dtype=np.int32)
        z_ok = np.all(np.abs(y+shift) < g1-b, axis=1)
        r = rng.integers(0, Q, size=(size, n2), dtype=np.int32)
        r_ok = np.all(np.abs(low_bits(r, g2)) < g2-b, axis=1)
        hits += [np.count_nonzero(z_ok), np.count_nonzero(r_ok), np.count_nonzero(z_ok & r_ok)]
    return hits


def early_compare(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x != y:
            return False
    return True


def welch_t(a, b):
    return (statistics.mean(a)-statistics.mean(b))/math.sqrt(
        statistics.variance(a)/len(a)+statistics.variance(b)/len(b))


def timing_test(per_class, seed):
    rng = random.Random(seed)
    reference = bytes(1024)
    fixed = bytes(1023)+b'\x01'
    classes = [0]*per_class + [1]*per_class
    rng.shuffle(classes)
    inputs = []
    for cls in classes:
        data = fixed if cls == 0 else rng.randbytes(1023)+b'\x01'
        inputs.append((cls, bytes(bytearray(data))))
    for label, function in [('early-exit', early_compare), ('compare_digest', hmac.compare_digest)]:
        assert function(reference, reference)
        assert not function(reference, fixed)
        for _, candidate in inputs[:1000]:
            function(reference, candidate)
        times = ([], [])
        for cls, candidate in inputs:
            start = time.perf_counter_ns()
            function(reference, candidate)
            elapsed = time.perf_counter_ns()-start
            times[cls].append(elapsed)
        t = welch_t(*times)
        print(f'  {label:<15s} | n={len(times[0])} | '
              f'mean0={statistics.mean(times[0]):>8.1f} ns | '
              f'mean1={statistics.mean(times[1]):>8.1f} ns | '
              f't={t:>+9.3f} | |t|>4.5: {abs(t) > 4.5}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=30000)
    parser.add_argument('--per-class', type=int, default=12000)
    parser.add_argument('--seed', type=int, default=204)
    args = parser.parse_args()
    if args.trials < 1000 or args.per_class < 10000 or args.seed < 0:
        parser.error('use >=1000 trials, >= 10000 timing observations per class and seed >= 0')
    print('FIPS 204: 1')
    print(f'seed={args.seed}, trials per profile={args.trials}, q={Q}, N={N}')
    print('\n1. exhaustive formula verification')
    check_formulas()
    
    print('\n2. acceptance probabilities (first two checks only)')
    for i, p in enumerate(PROFILES):
        pz, pr, joint, exponential, power = probabilities(p)
        print(f'\n[{p.name}] k={p.k}, ell={p.ell}, eta={p.eta}, tau={p.tau}, beta={p.beta}, '
              f'gamma1={p.gamma1}, gamma2={p.gamma2}, sig={p.signature} B')
        print(f'  Exact : P_z={pz:.6f}, P_r={pr:.6f}, P_joint={joint:.6f}, '
              f'E_attempts={1/joint:.4f} (FIPS Table 1: {p.fips_attempts:.2f})')
        print(f'  Approx: exp P={exponential:.6f} (E={1/exponential:.4f}), '
              f'power P={power:.6f} (E={1/power:.4f})')
              
        hits = simulate(p, args.trials, args.seed+i)
        for name, count, theory in zip(('z', 'r', 'joint'), hits, (pz, pr, joint)):
            empirical = count / args.trials
            se = math.sqrt(theory * (1 - theory) / args.trials)
            zscore = (empirical - theory) / se
            print(f'  MC {name:<5s}: {count:>5d}/{args.trials} | p={empirical:.6f} | '
                  f'z={zscore:>+6.3f} | within 4 SE: {abs(zscore) <= 4}')
        print(f'  MC E_attempts = {args.trials/hits[2]:.4f} | '
              f'ct0 bound ({p.tau*4096} < {p.gamma2}): {p.tau*4096 < p.gamma2}')
    
    print('\n3. timing experiment (dummy)')
    print('|t| > 4.5')
    for i in range(3):
        print(f'\nrun {i+1}, seed={args.seed+100+i}')
        timing_test(args.per_class, args.seed+100+i)

if __name__ == '__main__':
    main()
