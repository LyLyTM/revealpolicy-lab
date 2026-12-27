"""Exact (Fraction) model of reveal policies in masked diffusion LMs.

A table gives, for every partial state (tuple of -1/0/1, -1 = masked)
and every masked position i, the conditional P(x_i = 1 | state).
A causal reveal policy repeatedly picks a masked position and reveals
a token sampled from that conditional (or greedily).  When the
conditionals are *compatible* (they all come from one joint law) the
final answer law does not depend on the policy; when they are not,
the policy is part of the decoder.  Everything here is exact rational
arithmetic -- no Monte Carlo anywhere.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product

F = Fraction
MASK = -1


def assignments(n):
    return list(product((0, 1), repeat=n))


def states(n):
    return list(product((MASK, 0, 1), repeat=n))


def masked_positions(state):
    return [i for i, v in enumerate(state) if v == MASK]


def reveal(state, i, v):
    return state[:i] + (v,) + state[i + 1:]


# ---------------------------------------------------------------- tables

class JointTable:
    """Compatible conditionals derived from one joint law over {0,1}^n."""

    def __init__(self, joint):
        # joint: dict assignment -> Fraction, sums to 1
        self.joint = dict(joint)
        self.n = len(next(iter(joint)))

    def cond(self, state, i):
        num = den = F(0)
        for a, q in self.joint.items():
            if all(s == MASK or s == a[j] for j, s in enumerate(state)):
                den += q
                if a[i] == 1:
                    num += q
        return num / den if den else F(1, 2)


class MeanFieldTable:
    """p(x_i=1 | state) depends on the revealed balance k = #1 - #0
    through a response curve g[k], tilted by a per-position odds bias.

    g increasing in k = herding/copying conditionals, g decreasing =
    anti-copying.  Generic choices are incompatible: no single joint
    law realises all of these conditionals at once.
    """

    def __init__(self, g, bias):
        self.g = dict(g)          # k -> Fraction in (0,1)
        self.bias = tuple(bias)   # odds multipliers, Fraction > 0
        self.n = len(bias)

    def cond(self, state, i):
        k = sum(1 if v == 1 else -1 for v in state if v != MASK)
        base = self.g[k]
        odds = self.bias[i] * base / (1 - base)
        return odds / (1 + odds)


class PairTable:
    """n=2 with fully explicit conditionals.

    p1 = P(x0=1), p2 = P(x1=1) at the fully masked state;
    q1[v] = P(x0=1 | x1=v), q2[v] = P(x1=1 | x0=v).
    """

    n = 2

    def __init__(self, p1, p2, q1, q2):
        self.p = (p1, p2)
        self.q = (tuple(q1), tuple(q2))  # q[i][value of other]

    def cond(self, state, i):
        other = state[1 - i]
        if other == MASK:
            return self.p[i]
        return self.q[i][other]

    def compatible_joint(self):
        """The joint forced by revealing 0 then 1, if it also matches
        every other conditional; else None."""
        joint = {}
        for a in (0, 1):
            for b in (0, 1):
                pa = self.p[0] if a else 1 - self.p[0]
                pb = self.q[1][a] if b else 1 - self.q[1][a]
                joint[(a, b)] = pa * pb
        t = JointTable(joint)
        for state in states(2):
            for i in masked_positions(state):
                if t.cond(state, i) != self.cond(state, i):
                    return None
        return joint


class DictTable:
    """Arbitrary conditionals: conds[(state, i)] -> Fraction."""

    def __init__(self, n, conds):
        self.n = n
        self.conds = dict(conds)

    def cond(self, state, i):
        return self.conds[(state, i)]


def temper(p, beta):
    """Sharpen (beta>1) or flatten (beta<1) a probability; beta=None
    is the greedy limit.  Integer betas keep everything rational."""
    if beta is None:
        return F(1) if p > F(1, 2) else F(0) if p < F(1, 2) else F(1, 2)
    if beta == 0:
        return F(1, 2)
    a, b = p ** beta, (1 - p) ** beta
    return a / (a + b)


# -------------------------------------------------------------- policies
# A deterministic causal policy maps a state to the next position.
# Token reveal is by sampling (beta=1), tempering, or greedy (beta=None
# with deterministic argmax token, ties sampled 50/50 via temper).

def order_policy(order):
    rank = {pos: r for r, pos in enumerate(order)}
    return lambda state: min(masked_positions(state), key=lambda i: rank[i])


def confidence_policy(table, tie="low"):
    def pol(state):
        cands = masked_positions(state)
        conf = {i: max(table.cond(state, i), 1 - table.cond(state, i))
                for i in cands}
        best = max(conf.values())
        tied = [i for i in cands if conf[i] == best]
        return tied[0] if tie == "low" else tied[-1]
    return pol


def law(table, policy, beta=1, start=None):
    """Exact final-answer law under a deterministic causal policy."""
    n = table.n
    start = start if start is not None else (MASK,) * n

    @lru_cache(maxsize=None)
    def rec(state):
        if MASK not in state:
            return ((state, F(1)),)
        i = policy(state)
        p = temper(table.cond(state, i), beta)
        out = {}
        for v, pv in ((1, p), (0, 1 - p)):
            if pv == 0:
                continue
            for a, q in rec(reveal(state, i, v)):
                out[a] = out.get(a, F(0)) + pv * q
        return tuple(sorted(out.items()))

    return dict(rec(start))


def random_order_law(table, beta=1, start=None):
    """Mixture over all reveal orders (uniform), tokens sampled."""
    n = table.n
    start = start if start is not None else (MASK,) * n
    masked = masked_positions(start)
    out = {}
    orders = list(permutations(masked))
    for order in orders:
        for a, q in law(table, order_policy(order), beta, start).items():
            out[a] = out.get(a, F(0)) + q / len(orders)
    return out


def parallel_law(table, beta=1, start=None):
    """Reveal every masked position at once, independently, from the
    current conditionals (one model evaluation)."""
    n = table.n
    start = start if start is not None else (MASK,) * n
    masked = masked_positions(start)
    out = {}
    for vals in product((0, 1), repeat=len(masked)):
        q = F(1)
        a = list(start)
        for i, v in zip(masked, vals):
            p = temper(table.cond(start, i), beta)
            q *= p if v else 1 - p
            a[i] = v
        if q:
            out[tuple(a)] = out.get(tuple(a), F(0)) + q
    return out


def block_law(table, order, block, beta=1):
    """Reveal in blocks of `block` positions (parallel inside a block,
    sequential across blocks); evaluations = ceil(n/block)."""
    state_law = {(MASK,) * table.n: F(1)}
    groups = [order[k:k + block] for k in range(0, len(order), block)]
    for group in groups:
        nxt = {}
        for state, qs in state_law.items():
            for vals in product((0, 1), repeat=len(group)):
                q = qs
                a = list(state)
                for i, v in zip(group, vals):
                    p = temper(table.cond(state, i), beta)
                    q *= p if v else 1 - p
                    a[i] = v
                if q:
                    nxt[tuple(a)] = nxt.get(tuple(a), F(0)) + q
        state_law = nxt
    return state_law


def tv(law_a, law_b):
    keys = set(law_a) | set(law_b)
    return sum(abs(law_a.get(k, F(0)) - law_b.get(k, F(0)))
               for k in keys) / 2


def expected_utility(answer_law, utility):
    return sum(q * utility[a] for a, q in answer_law.items())


# ------------------------------------------------------- Bellman / budget

def bellman(table, utility, beta=1):
    """Optimal adaptive reveal policy by exact DP over states.
    Returns (value at fully masked state, policy dict state->position,
    value function dict)."""
    n = table.n
    value = {}
    policy = {}

    def rec(state):
        if state in value:
            return value[state]
        if MASK not in state:
            value[state] = utility[state]
            return value[state]
        best, best_i = None, None
        for i in masked_positions(state):
            p = temper(table.cond(state, i), beta)
            v = p * rec(reveal(state, i, 1)) + (1 - p) * rec(reveal(state, i, 0))
            if best is None or v > best:
                best, best_i = v, i
        value[state] = best
        policy[state] = best_i
        return best

    root = (MASK,) * n
    return rec(root), policy, value


def budget_value(table, utility, budget, beta=1):
    """Optimal expected utility with at most `budget` model
    evaluations.  Each evaluation either reveals one chosen position
    (sampling its token) or stops and fills all remaining positions in
    parallel from the current conditionals.  budget=1 is pure parallel
    fill; budget>=n+... sequential reveal needs n evaluations, and the
    last position can always be filled by the stopping move, so
    budget=n-1 already reaches the unconstrained Bellman value when
    the final fill is a single position.  Returns (value, first move)
    where a move is a position or 'stop'."""
    n = table.n

    @lru_cache(maxsize=None)
    def rec(state, b):
        if MASK not in state:
            return utility[state]
        if b <= 1:
            return expected_utility(parallel_law(table, beta, state), utility)
        best = expected_utility(parallel_law(table, beta, state), utility)
        for i in masked_positions(state):
            p = temper(table.cond(state, i), beta)
            v = (p * rec(reveal(state, i, 1), b - 1)
                 + (1 - p) * rec(reveal(state, i, 0), b - 1))
            if v > best:
                best = v
        return best

    root = (MASK,) * n
    return rec(root, budget)


def truncated_confidence_value(table, utility, budget, beta=1):
    """Confidence ordering for budget-1 reveals, then parallel fill."""
    n = table.n
    pol = confidence_policy(table)

    @lru_cache(maxsize=None)
    def rec(state, b):
        if MASK not in state:
            return utility[state]
        if b <= 1:
            return expected_utility(parallel_law(table, beta, state), utility)
        i = pol(state)
        p = temper(table.cond(state, i), beta)
        return (p * rec(reveal(state, i, 1), b - 1)
                + (1 - p) * rec(reveal(state, i, 0), b - 1))

    return rec((MASK,) * n, budget)


# ---------------------------------------------------------------- voting

def vote_accuracy(path_laws, target, answer_of=lambda a: a):
    """Exact plurality-vote accuracy of an ensemble whose paths have
    the given answer laws (independent paths).  Ties break toward the
    smallest answer in sorted order.  This is the finite-ensemble
    formula: accuracy is a function of the per-path laws only."""
    supports = []
    answers = set()
    for l in path_laws:
        agg = {}
        for a, qa in l.items():
            ans = answer_of(a)
            agg[ans] = agg.get(ans, F(0)) + qa
            answers.add(ans)
        supports.append(agg)
    answers = sorted(answers)
    idx = {ans: k for k, ans in enumerate(answers)}
    # DP over vote-count vectors (paths are independent, not identical)
    dp = {(0,) * len(answers): F(1)}
    for agg in supports:
        nxt = {}
        for counts, q in dp.items():
            for ans, qa in agg.items():
                c = list(counts)
                c[idx[ans]] += 1
                c = tuple(c)
                nxt[c] = nxt.get(c, F(0)) + q * qa
        dp = nxt
    total = F(0)
    for counts, q in dp.items():
        top = max(counts)
        winner = answers[min(k for k, c in enumerate(counts) if c == top)]
        if winner == target:
            total += q
    return total


# ------------------------------------------------- all deterministic laws

def all_deterministic_laws(table, beta=1):
    """Every deterministic causal policy's final law (n small).
    Policies differ only in the choice at each reachable state."""
    n = table.n
    # reachable decision states: any state with >=2 masked
    decision_states = [s for s in states(n) if len(masked_positions(s)) >= 2]
    laws = []
    choices_list = [masked_positions(s) for s in decision_states]
    for combo in product(*choices_list):
        choice = dict(zip(decision_states, combo))
        pol = lambda state: choice.get(state, masked_positions(state)[0])
        laws.append(law(table, pol, beta))
    return laws


def weighted_utility(n, weights):
    return {a: F(sum(w for w, v in zip(weights, a) if v), sum(weights))
            for a in assignments(n)}


def exact_match_utility(n, target):
    return {a: F(1) if a == target else F(0) for a in assignments(n)}
