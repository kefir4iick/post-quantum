from __future__ import annotations
import argparse
import csv
from pathlib import Path
from math import log
from random import Random
from statistics import mean, median, quantiles
from time import perf_counter_ns
from attack import recover
from tins import MU, SIZES, keygen, sign, verify

ROOT = Path(__file__).resolve().parent


def timed_sign(sk, msg, mode, rng):
    start = perf_counter_ns()
    sig = sign(sk, msg, mode, rng)
    return sig, perf_counter_ns() - start


def run(trials: int, seed: int) -> list[dict]:
    rows = []
    for d in SIZES:
        rng = Random(seed + d)  
        warm = Random(d)
        for _ in range(5):
            sk, pk = keygen(d, warm)
            sig = sign(sk, b"warmup", "narrow", warm)
            recover(pk, b"warmup", sig, "narrow")
        for i in range(trials):
            sk, pk = keygen(d, rng)
            msg = f"benchmark/{d}/{i}".encode()
            if i % 2 == 0:
                narrow, sign_narrow_ns = timed_sign(sk, msg, "narrow", rng)
                full, sign_full_ns = timed_sign(sk, msg, "full", rng)
            else:
                full, sign_full_ns = timed_sign(sk, msg, "full", rng)
                narrow, sign_narrow_ns = timed_sign(sk, msg, "narrow", rng)
            start = perf_counter_ns()
            a = recover(pk, msg, narrow, "narrow")
            total_ns = perf_counter_ns() - start
            b = recover(pk, msg, full, "full")
            c = recover(pk, msg, full, "full", force_narrow=True)
            rows.append({
                "witness_bits": d, "mask_bits_narrow": MU, "trial": i + 1,
                "seed": seed + d, "narrow_recovered": int(a.success and a.witness == sk.witness),
                "full_recovered": int(b.success and b.witness == sk.witness),
                "forced_narrow_recovered": int(c.success and c.witness == sk.witness),
                "full_status": b.status, "forced_narrow_status": c.status,
                "rank_first": a.first_rank, "rank_total": a.rank,
                "rank_full": b.rank, "rank_forced": c.rank,
                "equations": a.equations, "signature_queries": a.signature_queries,
                "internal_executions": a.executions, "row_xors": a.row_xors,
                "attack_total_ns": total_ns, "solve_ns": a.solve_ns,
                "sign_narrow_ns": sign_narrow_ns, "sign_full_ns": sign_full_ns,
                "verify_narrow": int(verify(pk, msg, narrow, "narrow")),
                "verify_full": int(verify(pk, msg, full, "full")),
            })
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for d in SIZES:
        group = [r for r in rows if r["witness_bits"] == d]
        n = len(group)
        a = [r["attack_total_ns"] / 1e6 for r in group]
        b = [r["solve_ns"] / 1e6 for r in group]
        aq, bq = quantiles(a, n=4, method="inclusive"), quantiles(b, n=4, method="inclusive")
        summary.append({
            "d": d, "trials": n,
            "narrow": sum(r["narrow_recovered"] for r in group),
            "full": sum(r["full_recovered"] for r in group),
            "forced": sum(r["forced_narrow_recovered"] for r in group),
            "verified_narrow": sum(r["verify_narrow"] for r in group),
            "verified_full": sum(r["verify_full"] for r in group),
            "mean_queries": mean(r["signature_queries"] for r in group),
            "mean_rank_first": mean(r["rank_first"] for r in group),
            "mean_rank": mean(r["rank_total"] for r in group),
            "median_attack_ms": median(a), "attack_q1_ms": aq[0], "attack_q3_ms": aq[2],
            "median_solve_ms": median(b), "solve_q1_ms": bq[0], "solve_q3_ms": bq[2],
            "mean_row_xors": mean(r["row_xors"] for r in group),
            "median_sign_narrow_ms": median(r["sign_narrow_ns"] / 1e6 for r in group),
            "median_sign_full_ms": median(r["sign_full_ns"] / 1e6 for r in group),
        })
    return summary


def extrapolate(summary: list[dict]) -> tuple[float, list[dict]]:
    first, last = summary[0], summary[-1]
    exponent = log(last["median_solve_ms"] / first["median_solve_ms"]) / log(last["d"] / first["d"])
    points = []
    for name, k, n in (("Tins128", 276, 140), ("Tins256", 528, 268), ("Tins512", 1044, 524)):
        d = 2 * (n - 2)
        factor = d / last["d"]
        points.append({"name": name, "k": k, "d": d, "rows_per_execution": k - MU, "empirical_model_ms": last["median_solve_ms"] * factor ** exponent, "cubic_model_ms": last["median_solve_ms"] * factor ** 3})
    return exponent, points


def plot(summary: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [r["d"] for r in summary]
    fig, ax = plt.subplots(figsize=(8.6, 5.1), layout="constrained")
    for metric, q1, q3, label, color, marker in (
        ("median_attack_ms", "attack_q1_ms", "attack_q3_ms", "Повний час атаки", "#176087", "o"),
        ("median_solve_ms", "solve_q1_ms", "solve_q3_ms", "Лише метод Гауса", "#b65e23", "s"),
    ):
        y = [r[metric] for r in summary]
        error = [[r[metric] - r[q1] for r in summary], [r[q3] - r[metric] for r in summary]]
        ax.errorbar(x, y, yerr=error, label=label, color=color, marker=marker,
                    linewidth=2, capsize=4)
    last = summary[-1]
    ax.plot(x, [last["median_solve_ms"] * (d / last["d"]) ** 3 for d in x], "--", color="#777777", label="O(d³), нормовано за останньою точкою")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(x, labels=[str(d) for d in x])
    ax.set_xlabel("Розмір синтетичного секрету d, біт")
    ax.set_ylabel("Час, мс (логарифмічна шкала)")
    ax.set_title("Масштабування лінійного відновлення у моделі Tins", loc="left", fontweight="bold", pad=14)
    ax.grid(True, which="major", alpha=0.22)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.text(0.98, 0.03, f"{last['trials']} ключів на розмір; медіана та IQR.\n"
            "1 підпис, 2 внутрішні виконання. Не таймінги справжньої Tins.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#444444")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--summarize-existing", action="store_true",
                        help="Read the saved CSV without rerunning or changing results")
    args = parser.parse_args()
    if args.trials < 100:
        parser.error("At least 100 trials per size are required by the course")
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    if args.summarize_existing:
        with (results / "benchmark.csv").open(newline="", encoding="utf-8") as f:
            rows = [{k: (v if k.endswith("status") else int(v)) for k, v in row.items()}
                    for row in csv.DictReader(f)]
    else:
        rows = run(args.trials, args.seed)
        with (results / "benchmark.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = summarize(rows)
    if not args.summarize_existing:
        plot(summary, results / "scaling.png")
    for r in summary:
        print(f"d={r['d']}, N={r['trials']}: recovered narrow/full/forced="
              f"{r['narrow']}/{r['full']}/{r['forced']}; "
              f"verified narrow/full={r['verified_narrow']}/{r['verified_full']}; "
              f"rank first={r['mean_rank_first']:.2f}, total={r['mean_rank']:.2f}; "
              f"queries={r['mean_queries']:.1f}; "
              f"attack={r['median_attack_ms']:.4f} ms, solve={r['median_solve_ms']:.4f} ms; "
              f"row XORs={r['mean_row_xors']:.1f}; "
              f"sign narrow/full={r['median_sign_narrow_ms']:.4f}/{r['median_sign_full_ms']:.4f} ms")
    exponent, projections = extrapolate(summary)
    print(f"Toy solver empirical exponent: {exponent:.3f}")
    for p in projections:
        print(f"{p['name']}: k={p['k']}, d={p['d']}; rows/exec={p['rows_per_execution']}; "
              f"illustrative empirical/cubic model={p['empirical_model_ms']:.2f}/{p['cubic_model_ms']:.2f} ms "
              "(not real Tins timing)")
    if args.summarize_existing:
        print(f"Read {len(rows)} saved trial rows; files unchanged")
    else:
        print(f"Wrote {len(rows)} trial rows: {results / 'benchmark.csv'}")
        print(f"Wrote plot: {results / 'scaling.png'}")
    if any(r["narrow"] != r["trials"] or r["full"] or r["forced"]
           or r["verified_narrow"] != r["trials"] or r["verified_full"] != r["trials"]
           for r in summary):
        raise SystemExit("Unexpected outcome; inspect the actual CSV rather than assuming success")


if __name__ == "__main__":
    main()
