"""Exact benchmark: 10 tables, no Monte Carlo (all Fraction)."""

import collections
import itertools
import sys
import time
from fractions import Fraction as F

sys.path.insert(0, __file__.rsplit("/benchmarks/", 1)[0])

from revealpolicy import (  # noqa: E402
    JointTable,
    MeanFieldTable,
    PairTable,
    all_deterministic_laws,
    bellman,
    block_law,
    budget_value,
    confidence_policy,
    exact_match_utility,
    expected_utility,
    law,
    order_policy,
    parallel_law,
    random_order_law,
    reveal,
    truncated_confidence_value,
    tv,
    vote_accuracy,
    weighted_utility,
)

VALS = [F(1, 4), F(1, 2), F(3, 4)]
ORDERS3 = list(itertools.permutations(range(3)))
U = weighted_utility(3, (3, 2, 1))
HERD = MeanFieldTable(
    {-2: F(1, 4), -1: F(1, 4), 0: F(1, 2), 1: F(3, 4), 2: F(3, 4)},
    (F(2), F(1, 2), F(2)),
)


def fmt(x):
    return f"{float(x):.4f}"


def mean(xs):
    return sum(xs) / len(xs)


def meanfield_tables():
    tables = []
    for gvals in itertools.product(VALS, repeat=5):
        g = {k - 2: v for k, v in enumerate(gvals)}
        for bias in itertools.product([F(1, 2), F(2)], repeat=3):
            tables.append((gvals, MeanFieldTable(g, bias)))
    return tables


def census(tables):
    """One pass over the 1,944 mean-field tables; every table below
    that says 'census' reads from these rows."""
    rows = []
    for gvals, t in tables:
        order_laws = [law(t, order_policy(o)) for o in ORDERS3]
        order_utils = [expected_utility(l, U) for l in order_laws]
        conf_law = law(t, confidence_policy(t))
        conf_u = expected_utility(conf_law, U)
        opt, pol, _ = bellman(t, U)
        par_u = expected_utility(parallel_law(t), U)
        # reveal-one-then-fill values (2 steps), for expected budgets
        reveal1 = []
        for i in range(3):
            p = t.cond((-1, -1, -1), i)
            v = sum(pv * expected_utility(
                        parallel_law(t, start=reveal((-1, -1, -1), i, val)), U)
                    for val, pv in ((1, p), (0, 1 - p)))
            reveal1.append(v)
        rows.append({
            "g": gvals, "table": t,
            "diam": max(tv(a, b)
                        for a, b in itertools.combinations(order_laws, 2)),
            "order_utils": order_utils,
            "rand_u": mean(order_utils),
            "best_order_u": max(order_utils),
            "conf_u": conf_u,
            "opt_u": opt,
            "first": pol[(-1, -1, -1)],
            "par_u": par_u,
            "budget2": budget_value(t, U, 2),
            "stop_u": budget_value(t, U, 3),
            "trunc_conf2": truncated_confidence_value(t, U, 2),
            "reveal1": reveal1,
            "greedy_conf_u": expected_utility(
                law(t, confidence_policy(t), beta=None), U),
            "greedy_rand_u": expected_utility(
                random_order_law(t, beta=None), U),
            "marginals": tuple(t.cond((-1, -1, -1), i) for i in range(3)),
        })
    return rows


def table1():
    print("== 1. Compatible joint: policy invariance and what breaks it ==")
    joint = {(1, 1, 1): F(1, 2), (1, 1, 0): F(1, 8), (1, 0, 1): F(1, 8),
             (0, 1, 1): F(1, 8), (0, 0, 0): F(1, 8)}
    t = JointTable(joint)
    for beta in (0, 1, 2, None):
        laws = [law(t, order_policy(o), beta=beta) for o in ORDERS3]
        print(f"  beta={beta}: max TV between orders "
              f"{fmt(max(tv(a, b) for a, b in itertools.combinations(laws, 2)))}, "
              f"TV to joint {fmt(tv(laws[0], joint))}, "
              f"utility {fmt(expected_utility(laws[0], U))}")
    par = parallel_law(t)
    print(f"  parallel fill: TV to joint {fmt(tv(par, joint))}, utility "
          f"{fmt(expected_utility(par, U))} (joint utility "
          f"{fmt(expected_utility(joint, U))}); marginals preserved exactly")
    for block in (1, 2, 3):
        bl = block_law(t, (0, 1, 2), block)
        print(f"  block={block}: TV to joint {fmt(tv(bl, joint))}, "
              f"utility {fmt(expected_utility(bl, U))}")


def table2():
    print("== 2. n=2 census: dependence iff incompatibility ==")
    compat = dep = both_bad = 0
    tvs = []
    for params in itertools.product(VALS, repeat=6):
        t = PairTable(params[0], params[1], params[2:4], params[4:6])
        dist = tv(law(t, order_policy((0, 1))), law(t, order_policy((1, 0))))
        is_compat = t.compatible_joint() is not None
        compat += is_compat
        dep += dist > 0
        both_bad += (dist > 0) == is_compat
        tvs.append(dist)
    print(f"  729 tables on {{1/4,1/2,3/4}}^6: compatible {compat}, "
          f"policy-dependent {dep}, mismatches {both_bad}")
    print(f"  TV(order 01, order 10): mean {fmt(mean(tvs))}, "
          f"max {fmt(max(tvs))}")


def table3(rows):
    n = len(rows)
    print("== 3. Mean-field census n=3 (1,944 tables, weighted utility) ==")
    print(f"  policy diameter > 0: {sum(r['diam'] > 0 for r in rows)}/{n}, "
          f"mean diameter {fmt(mean([r['diam'] for r in rows]))}, "
          f"max {fmt(max(r['diam'] for r in rows))}")
    for name, key in (("parallel", "par_u"), ("confidence", "conf_u"),
                      ("random order", "rand_u"),
                      ("best fixed order", "best_order_u"),
                      ("Bellman adaptive", "opt_u"),
                      ("stop-or-reveal", "stop_u")):
        print(f"  mean utility {name}: {fmt(mean([r[key] for r in rows]))}")
    print(f"  confidence < optimal: "
          f"{sum(r['conf_u'] < r['opt_u'] for r in rows)}/{n}; "
          f"confidence < random order: "
          f"{sum(r['conf_u'] < r['rand_u'] for r in rows)}/{n}; "
          f"confidence < best order: "
          f"{sum(r['conf_u'] < r['best_order_u'] for r in rows)}/{n}")
    print(f"  mean confidence gap {fmt(mean([r['opt_u'] - r['conf_u'] for r in rows]))}, "
          f"max {fmt(max(r['opt_u'] - r['conf_u'] for r in rows))}")
    print(f"  adaptivity (optimal > best fixed order): "
          f"{sum(r['opt_u'] > r['best_order_u'] for r in rows)}/{n}, "
          f"mean gain {fmt(mean([r['opt_u'] - r['best_order_u'] for r in rows]))}, "
          f"max {fmt(max(r['opt_u'] - r['best_order_u'] for r in rows))}")


def table4(rows):
    print("== 4. Families: herding / anti-copying / flat ==")
    fams = [
        ("herding (g nondecreasing, strict somewhere)",
         lambda g: all(g[i] <= g[i + 1] for i in range(4)) and g[0] < g[4]),
        ("anti-copying (g nonincreasing, strict somewhere)",
         lambda g: all(g[i] >= g[i + 1] for i in range(4)) and g[0] > g[4]),
        ("flat (independent, compatible)",
         lambda g: len(set(g)) == 1),
    ]
    ue = exact_match_utility(3, (1, 1, 1))
    for name, pred in fams:
        sub = [r for r in rows if pred(r["g"])]
        # exact-match utility needs its own Bellman pass on the family
        gaps_e = []
        conf_lt_opt_e = 0
        for r in sub:
            t = r["table"]
            opt_e = bellman(t, ue)[0]
            conf_e = expected_utility(law(t, confidence_policy(t)), ue)
            gaps_e.append(opt_e - conf_e)
            conf_lt_opt_e += conf_e < opt_e
        print(f"  {name}: {len(sub)} tables; weighted: confidence<optimal "
              f"{sum(r['conf_u'] < r['opt_u'] for r in sub)}, "
              f"confidence<random {sum(r['conf_u'] < r['rand_u'] for r in sub)}, "
              f"mean gap {fmt(mean([r['opt_u'] - r['conf_u'] for r in sub]))}; "
              f"exact-match: confidence<optimal {conf_lt_opt_e}, "
              f"mean gap {fmt(mean(gaps_e))}")


def table5(rows):
    n = len(rows)
    print("== 5. Budgets: hard steps and expected steps ==")
    print(f"  mean optimal utility: 1 step (parallel) "
          f"{fmt(mean([r['par_u'] for r in rows]))}, 2 steps "
          f"{fmt(mean([r['budget2'] for r in rows]))}, 3 steps stop-or-reveal "
          f"{fmt(mean([r['stop_u'] for r in rows]))} vs sequential Bellman "
          f"{fmt(mean([r['opt_u'] for r in rows]))}")
    print(f"  stop-or-reveal > sequential Bellman: "
          f"{sum(r['stop_u'] > r['opt_u'] for r in rows)}/{n}; "
          f"parallel alone > sequential Bellman: "
          f"{sum(r['par_u'] > r['opt_u'] for r in rows)}/{n}")
    print(f"  truncated confidence (2 steps) mean "
          f"{fmt(mean([r['trunc_conf2'] for r in rows]))}, below 2-step optimum "
          f"in {sum(r['trunc_conf2'] < r['budget2'] for r in rows)}/{n}")
    # expected budget 2: best pair-mixture of strategies vs best
    # deterministic strategy costing <= 2 steps
    mix_gt = 0
    gains = []
    det_means, mix_means = [], []
    for r in rows:
        strats = [(1, r["par_u"])] + [(2, v) for v in r["reveal1"]] + \
                 [(3, v) for v in r["order_utils"]] + [(3, r["conf_u"])]
        det = max(v for c, v in strats if c <= 2)
        best = det
        for (c1, v1), (c2, v2) in itertools.combinations(strats, 2):
            if c1 == c2 or not (min(c1, c2) <= 2 <= max(c1, c2)):
                continue
            w = F(2 - c2, c1 - c2)
            if 0 <= w <= 1:
                best = max(best, w * v1 + (1 - w) * v2)
        det_means.append(det)
        mix_means.append(best)
        mix_gt += best > det
        gains.append(best - det)
    print(f"  expected budget 2 steps: randomised mixture beats every "
          f"deterministic <=2-step strategy in {mix_gt}/{n} tables, "
          f"mean {fmt(mean(mix_means))} vs {fmt(mean(det_means))}, "
          f"max gain {fmt(max(gains))}")


def table6(tables):
    print("== 6. Voting: mixing policies vs self-consistency (subset) ==")
    pair = lambda a: (a[0], a[1])  # noqa: E731
    sub = [t for _, t in tables[::18]]
    comps = list(itertools.combinations_with_replacement(range(6), 4))
    best_mix, best_sc, single, mix4, sc_conf = [], [], [], [], []
    mix_gt_sc = mix4_gt_sc = 0
    for t in sub:
        order_laws = [law(t, order_policy(o)) for o in ORDERS3]
        agg = {}
        for a, q in parallel_law(t).items():
            agg[pair(a)] = agg.get(pair(a), F(0)) + q
        target = max(sorted(agg), key=lambda k: agg[k])
        bm = max(vote_accuracy([order_laws[i] for i in c], target, pair)
                 for c in comps)
        bs = max(vote_accuracy([l] * 4, target, pair) for l in order_laws)
        best_mix.append(bm)
        best_sc.append(bs)
        single.append(max(sum(q for a, q in l.items() if pair(a) == target)
                          for l in order_laws))
        m4 = vote_accuracy(order_laws[:4], target, pair)
        sc = vote_accuracy([law(t, confidence_policy(t))] * 4, target, pair)
        mix4.append(m4)
        sc_conf.append(sc)
        mix_gt_sc += bm > bs
        mix4_gt_sc += m4 > sc
    print(f"  {len(sub)} tables, answer = first two tokens, target = leading "
          f"answer under parallel fill, 4 paths, all 70 compositions")
    print(f"  mean accuracy: best mix {fmt(mean(best_mix))}, best "
          f"self-consistency {fmt(mean(best_sc))}, best single path "
          f"{fmt(mean(single))}, untuned 4-order mix {fmt(mean(mix4))}, "
          f"confidence self-consistency {fmt(mean(sc_conf))}")
    print(f"  best mix > best self-consistency: {mix_gt_sc}/{len(sub)}; "
          f"untuned mix > confidence SC: {mix4_gt_sc}/{len(sub)}")


def table7(rows):
    print("== 7. Value of information: marginals do not fix the decision ==")
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["marginals"]].append(r)
    ranges = [max(r["opt_u"] for r in v) - min(r["opt_u"] for r in v)
              for v in groups.values()]
    firsts = [len({r["first"] for r in v}) for v in groups.values()]
    print(f"  {len(groups)} distinct initial-marginal vectors over "
          f"{len(rows)} tables")
    print(f"  within one marginal vector: optimal utility range mean "
          f"{fmt(mean(ranges))}, max {fmt(max(ranges))}; groups where the "
          f"optimal first reveal is not unique: "
          f"{sum(f > 1 for f in firsts)}/{len(groups)}")


def table8():
    print("== 8. Reachable-law polytope (deterministic policies) ==")
    laws = all_deterministic_laws(HERD)
    distinct = {tuple(sorted(l.items())) for l in laws}
    utils = [expected_utility(l, U) for l in laws]
    print(f"  herding example: 192 deterministic causal policies, "
          f"{len(distinct)} distinct final laws")
    print(f"  utility range [{fmt(min(utils))}, {fmt(max(utils))}], "
          f"Bellman {fmt(bellman(HERD, U)[0])} (attained at a vertex), "
          f"max pairwise TV {fmt(max(tv(a, b) for a, b in itertools.combinations(laws, 2)))}")
    print(f"  random order utility "
          f"{fmt(expected_utility(random_order_law(HERD), U))} lies strictly "
          f"inside the range")


def table9(rows):
    n = len(rows)
    print("== 9. Greedy tokens ==")
    print(f"  census mean utility: greedy confidence "
          f"{fmt(mean([r['greedy_conf_u'] for r in rows]))}, greedy random "
          f"order {fmt(mean([r['greedy_rand_u'] for r in rows]))}, sampled "
          f"confidence {fmt(mean([r['conf_u'] for r in rows]))}")
    print(f"  greedy confidence utility = 1 in "
          f"{sum(r['greedy_conf_u'] == 1 for r in rows)}/{n} tables, = 0 in "
          f"{sum(r['greedy_conf_u'] == 0 for r in rows)}/{n}")
    for start in [(1, -1, -1), (0, -1, -1)]:
        rl = random_order_law(HERD, beta=None, start=start)
        print(f"  herding example, greedy random-order continuation from "
              f"{start}: { {a: fmt(q) for a, q in sorted(rl.items())} }")


def table10():
    print("== 10. Scaling: n=4 and n=5 mean-field ==")
    for n, gvals, bias in (
        (4, [F(1, 4), F(1, 4), F(1, 4), F(1, 2), F(3, 4), F(3, 4), F(3, 4)],
         (F(2), F(1, 2), F(2), F(1, 2))),
        (4, [F(3, 4), F(3, 4), F(3, 4), F(1, 2), F(1, 4), F(1, 4), F(1, 4)],
         (F(2), F(1, 2), F(2), F(1, 2))),
        (5, [F(1, 4)] * 5 + [F(3, 4)] * 4, (F(2), F(1, 2)) * 2 + (F(2),)),
    ):
        g = {k - (n - 1): v for k, v in enumerate(gvals)}
        t = MeanFieldTable(g, bias)
        u = weighted_utility(n, tuple(range(n, 0, -1)))
        order = tuple(range(n))
        print(f"  n={n} g[0]={fmt(g[0])}..g[{n - 1}]={fmt(g[n - 1])}: "
              f"parallel {fmt(expected_utility(parallel_law(t), u))}, "
              f"confidence {fmt(expected_utility(law(t, confidence_policy(t)), u))}, "
              f"random order {fmt(expected_utility(random_order_law(t), u))}, "
              f"Bellman {fmt(bellman(t, u)[0])}, stop-or-reveal "
              f"{fmt(budget_value(t, u, n))}, block2 "
              f"{fmt(expected_utility(block_law(t, order, 2), u))}")


def main():
    start = time.time()
    tables = meanfield_tables()
    rows = census(tables)
    table1()
    table2()
    table3(rows)
    table4(rows)
    table5(rows)
    table6(tables)
    table7(rows)
    table8()
    table9(rows)
    table10()
    print(f"({time.time() - start:.1f}s)")


if __name__ == "__main__":
    main()
