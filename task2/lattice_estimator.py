import argparse
import math
from pathlib import Path
import subprocess
import sys

Q = 8380417
N = 256
K = ELL = 4
CASES = [('ML-DSA-44', 2), ('ML-DSA-44 weakened (eta=1)', 1)]


def describe():
    for name, eta in CASES:
        sigma = (eta*(eta+1)/3)**0.5
        print(f'{name}: n={N*ELL}, m={N*K}, q={Q}, Xs=Xe=Uniform(-{eta},{eta}), '
              f'sigma={sigma:.9f}, sigma/q={sigma/Q:.9e}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, help='Path to cloned official Lattice Estimator repository')
    parser.add_argument('--check', action='store_true', help='Show parameters without requiring SageMath')
    args = parser.parse_args()
    print('Lattice Estimator: ML-DSA-44 vs weakened LWE model')
    print('Cost model: RC.ADPS16; n=256*ell, m=256*k. uniform small coefficients.')
    describe()
    if args.check:
        print('Parameter display only: no estimates computed.')
        return 0
    if args.repo:
        repo = args.repo.expanduser().resolve()
        sys.path.insert(0, str(repo))
        
    from estimator import LWE, ND, RC
    from sage.all import RR

    attacks = [('primal uSVP', LWE.primal_usvp), ('primal BDD', LWE.primal_bdd), ('dual', LWE.dual)]
    minima = []
    failed = False
    for name, eta in CASES:
        params = LWE.Parameters(n=N*ELL, m=N*K, q=Q, Xs=ND.Uniform(-eta, eta), Xe=ND.Uniform(-eta, eta))
        print(f'\n{name}: {params}', flush=True)
        values = []
        for label, attack in attacks:
            cost = attack(params, red_cost_model=RC.ADPS16)
            bits = float(RR(cost['rop']).log(2))
            print(f'\n  {label}: log2(rop)={bits:.3f}; {cost}', flush=True)
            values.append((bits, label))       
        if len(values) == len(attacks):
            minimum = min(values)
            minima.append(minimum)
            print(f'  min over three methods: {minimum[0]:.3f} bits ({minimum[1]})')
    if len(minima) == 2:
        print(f'\ndifference in minima (standard minus weakened): {minima[0][0]-minima[1][0]:.3f} bits')
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
