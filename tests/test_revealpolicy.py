import itertools
import unittest
from fractions import Fraction as F

from revealpolicy import (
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
    temper,
    truncated_confidence_value,
    tv,
    vote_accuracy,
    weighted_utility,
)

ORDERS3 = list(itertools.permutations(range(3)))
HERD = MeanFieldTable(
    {-2: F(1, 4), -1: F(1, 4), 0: F(1, 2), 1: F(3, 4), 2: F(3, 4)},
    (F(2), F(1, 2), F(2)),
)
JOINT = {
    (1, 1, 1): F(1, 2), (1, 1, 0): F(1, 8), (1, 0, 1): F(1, 8),
    (0, 1, 1): F(1, 8), (0, 0, 0): F(1, 8),
}
U = weighted_utility(3, (3, 2, 1))


class TestCompatible(unittest.TestCase):
    def test_all_orders_recover_joint(self):
        t = JointTable(JOINT)
        for o in ORDERS3:
            self.assertEqual(law(t, order_policy(o)), JOINT)

    def test_confidence_and_random_order_recover_joint(self):
        t = JointTable(JOINT)
        self.assertEqual(law(t, confidence_policy(t)), JOINT)
        self.assertEqual(random_order_law(t), JOINT)

    def test_temperature_breaks_invariance(self):
        t = JointTable(JOINT)
        laws = [law(t, order_policy(o), beta=2) for o in ORDERS3]
        self.assertGreater(
            max(tv(a, b) for a, b in itertools.combinations(laws, 2)), 0)

    def test_parallel_fill_keeps_marginals_not_joint(self):
        t = JointTable(JOINT)
        par = parallel_law(t)
        self.assertGreater(tv(par, JOINT), 0)
        for i in range(3):
            self.assertEqual(
                sum(q for a, q in par.items() if a[i] == 1),
                sum(q for a, q in JOINT.items() if a[i] == 1))

    def test_flat_mean_field_is_independent(self):
        t = MeanFieldTable({k: F(1, 4) for k in range(-2, 3)},
                           (F(2), F(1, 2), F(2)))
        laws = [law(t, order_policy(o)) for o in ORDERS3]
        for l in laws[1:]:
            self.assertEqual(l, laws[0])


class TestPairCensus(unittest.TestCase):
    def test_dependence_iff_incompatible_on_grid(self):
        vals = [F(1, 4), F(1, 2), F(3, 4)]
        compat = dep = 0
        for params in itertools.product(vals, repeat=6):
            t = PairTable(params[0], params[1], params[2:4], params[4:6])
            dist = tv(law(t, order_policy((0, 1))),
                      law(t, order_policy((1, 0))))
            is_compat = t.compatible_joint() is not None
            self.assertEqual(dist > 0, not is_compat)
            compat += is_compat
            dep += dist > 0
        self.assertEqual((compat, dep), (11, 718))


class TestBellmanAndBudget(unittest.TestCase):
    def test_bellman_dominates_orders_and_confidence(self):
        opt, _, _ = bellman(HERD, U)
        for o in ORDERS3:
            self.assertGreaterEqual(
                opt, expected_utility(law(HERD, order_policy(o)), U))
        self.assertGreaterEqual(
            opt, expected_utility(law(HERD, confidence_policy(HERD)), U))

    def test_budget_one_is_parallel(self):
        self.assertEqual(budget_value(HERD, U, 1),
                         expected_utility(parallel_law(HERD), U))

    def test_budget_monotone_and_stop_beats_sequential(self):
        b1, b2, b3 = (budget_value(HERD, U, b) for b in (1, 2, 3))
        self.assertLessEqual(b1, b2)
        self.assertLessEqual(b2, b3)
        # stopping to parallel-fill is an extra action sequential
        # Bellman does not have, and here it is strictly better
        self.assertGreater(b3, bellman(HERD, U)[0])

    def test_truncated_confidence_full_budget_is_confidence(self):
        self.assertEqual(
            truncated_confidence_value(HERD, U, 3),
            expected_utility(law(HERD, confidence_policy(HERD)), U))

    def test_all_deterministic_laws_max_is_bellman(self):
        laws = all_deterministic_laws(HERD)
        self.assertEqual(len(laws), 192)
        self.assertEqual(max(expected_utility(l, U) for l in laws),
                         bellman(HERD, U)[0])
        distinct = {tuple(sorted(l.items())) for l in laws}
        self.assertEqual(len(distinct), 12)


class TestBlocksAndGreedy(unittest.TestCase):
    def test_block_one_is_sequential_block_n_is_parallel(self):
        o = (2, 0, 1)
        self.assertEqual(block_law(HERD, o, 1), law(HERD, order_policy(o)))
        self.assertEqual(block_law(HERD, o, 3), parallel_law(HERD))

    def test_greedy_herding_locks_in(self):
        # one revealed 1 makes every remaining conditional favour 1
        rl = random_order_law(HERD, beta=None, start=(1, -1, -1))
        self.assertEqual(rl, {(1, 1, 1): F(1)})
        rl0 = random_order_law(HERD, beta=None, start=(0, -1, -1))
        self.assertEqual(rl0, {(0, 0, 0): F(1)})

    def test_temper_limits(self):
        self.assertEqual(temper(F(3, 4), 0), F(1, 2))
        self.assertEqual(temper(F(3, 4), 1), F(3, 4))
        self.assertEqual(temper(F(3, 4), None), F(1))
        self.assertEqual(temper(F(1, 2), None), F(1, 2))


class TestVoting(unittest.TestCase):
    def test_vote_dp_matches_brute_force(self):
        laws = [law(HERD, order_policy(o)) for o in ORDERS3[:4]]
        pair = lambda a: (a[0], a[1])
        brute = F(0)
        for combo in itertools.product(*[sorted(l.items()) for l in laws]):
            q = F(1)
            counts = {}
            for a, qa in combo:
                q *= qa
                counts[pair(a)] = counts.get(pair(a), 0) + 1
            top = max(counts.values())
            winner = min(k for k, c in counts.items() if c == top)
            if winner == (1, 1):
                brute += q
        self.assertEqual(vote_accuracy(laws, (1, 1), pair), brute)

    def test_binary_answer_mix_never_beats_best_path_repeated(self):
        # with a two-valued answer, plurality accuracy is monotone in
        # each path's target probability, so the best 4-path ensemble
        # repeats the single best path
        maj = lambda a: 1 if sum(a) >= 2 else 0
        laws = [law(HERD, order_policy(o)) for o in ORDERS3]
        best_sc = max(vote_accuracy([l] * 4, 1, maj) for l in laws)
        for combo in itertools.combinations_with_replacement(range(6), 4):
            acc = vote_accuracy([laws[i] for i in combo], 1, maj)
            self.assertLessEqual(acc, best_sc)


class TestUtilities(unittest.TestCase):
    def test_weighted_utility_is_fraction(self):
        self.assertTrue(all(isinstance(v, F) for v in U.values()))
        self.assertEqual(U[(1, 0, 1)], F(2, 3))

    def test_exact_match(self):
        u = exact_match_utility(3, (1, 1, 1))
        self.assertEqual(expected_utility(law(HERD, order_policy((0, 1, 2))), u),
                         law(HERD, order_policy((0, 1, 2)))[(1, 1, 1)])


if __name__ == "__main__":
    unittest.main()
