"""0/1 Knapsack Blitz v2 -- fastest exact solver (Python 3.13, stdlib only).

Reads the test batch from /input/<id>.in and writes answers to
/output/<id>.out.  Standard input is closed and stdout is not read.

Per case the solver picks the cheapest exact method, in order:
  * all usable items fit            -> sum of values (O(n))
  * per-weight top-k pruning        -> when W is tiny and n huge, keep
    only the floor(W/w) best items of each weight w (exact: at most
    that many can fit), then a small capacity DP
  * DP over capacities / values    -> when the cell count is small
    (n*W or n*total-value <= 60k), the textbook DP with a single
    list-comprehension inner loop (fastest pure-Python form measured)
  * branch and bound                -> items sorted by value/weight,
    fractional (LP) upper bound from exact integer prefix sums with a
    safety margin for the float sort order, greedy incumbent; run
    under a node budget, fall back to DP / meet-in-the-middle if the
    budget is spent (some near-equal-ratio cases need it)
  * meet in the middle              -> n <= 34, Pareto-pruned halves
  * Pareto-frontier DP              -> defensive fallback only (the
    rules guarantee one of the above always applies)

Usable items (weight <= W, value > 0) are filtered once in main(),
which also accumulates total weight / total value so solve_one never
re-scans the items.
"""

import heapq
import os
from bisect import bisect_right
from itertools import accumulate

INF = 1 << 62
# B&B node budget: a failed attempt costs ~3 ms, then we fall back.
BB_BUDGET = 4000
# Below this DP cell count, just run the DP (no B&B sort overhead).
# DP costs ~44 ns/cell and B&B setup ~0.1 ms, so the break-even is
# near 8k cells; above it B&B is usually several times faster.
DP_CELL_LIMIT = 8000
# Weight-group pruning only when the capacity is tiny and the case is
# item-heavy, so the prune pass pays for itself.
PRUNE_MAX_W = 500
PRUNE_MIN_RATIO = 20


def dp_capacity(items, W):
    """Max value, dp[c] = best value with total weight <= c.

    Items must be sorted by weight ascending so the active window
    (capped at the weight seen so far) stays as small as possible.
    The update dp[c] = max(dp[c], dp[c-w]+v) for c in w..cap runs as
    one list comprehension; zip(dp[w:cap+1], dp) pairs each dp[c] with
    the dp[c-w] from the same (unmodified, since the assignment lands
    only after the comprehension finishes) list, so no second slice
    copy is needed.  The fill step keeps dp the best-with-weight-<=c.
    """
    dp = [0] * (W + 1)
    seen = 0
    prev_cap = 0
    for w, v in items:
        seen += w
        cap = seen if seen < W else W
        # Newly reached capacities (prev_cap, cap] inherit the best
        # value so far: no subset of the items seen weighs more than
        # prev_cap, so dp[c] = dp[prev_cap] there.
        if cap > prev_cap:
            dp[prev_cap + 1:cap + 1] = [dp[prev_cap]] * (cap - prev_cap)
        dp[w:cap + 1] = [a if a >= (t := b + v) else t
                         for a, b in zip(dp[w:cap + 1], dp)]
        prev_cap = cap
    return dp[seen if seen < W else W]


def dp_value(items, W, total_v):
    """Min weight to reach each exact value; answer = max value with
    weight <= W.  Items must be sorted by value ascending so the
    active window stays small.  Same single-comprehension update as
    dp_capacity (zip pairs dp[v'] with dp[v'-v] from the unmodified
    list)."""
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    seen = 0
    for w, v in items:
        seen += v
        cap = seen if seen < total_v else total_v
        dp[v:cap + 1] = [a if a <= (t := b + w) else t
                         for a, b in zip(dp[v:cap + 1], dp)]
    # m[val] = min weight to reach value >= val (non-decreasing in val).
    mono = list(accumulate(reversed(dp), min))[::-1]
    return bisect_right(mono, W) - 1


def _pareto(items, W):
    """Pareto-optimal (weight, value) pairs for a half, sorted by
    weight with strictly increasing values, all weights <= W."""
    cur = [(0, 0)]
    for w, v in items:
        add = [(a + w, b + v) for a, b in cur if a + w <= W]
        merged = sorted(cur + add)
        pruned = []
        best = -1
        for a, b in merged:
            if b > best:
                pruned.append((a, b))
                best = b
        cur = pruned
    return cur


def mitm(items, W):
    """Meet in the middle with Pareto-pruned halves."""
    half = len(items) // 2
    left = _pareto(items[:half], W)
    right = _pareto(items[half:], W)
    rw = [a for a, _ in right]
    best = 0
    for a, b in left:
        j = bisect_right(rw, W - a) - 1
        if j >= 0:
            tot = b + right[j][1]
            if tot > best:
                best = tot
    return best


def pareto_dp(items, W):
    """General exact fallback: keep the Pareto frontier of (weight,
    value) pairs, built item by item.  Used only when no DP bound and
    no meet-in-the-middle applies (the rules guarantee this never
    happens); it never allocates by W or by total value."""
    cur = [(0, 0)]
    for w, v in items:
        add = [(a + w, b + v) for a, b in cur if a + w <= W]
        merged = sorted(cur + add)
        pruned = []
        best = -1
        for a, b in merged:
            if b > best:
                pruned.append((a, b))
                best = b
        cur = pruned
    return cur[-1][1] if cur else 0


def branch_and_bound(items, W, budget=BB_BUDGET):
    """Exact branch and bound.  Returns the optimum, or None if the
    node budget is spent (caller falls back to a DP / MITM).

    Items are visited in decreasing value/weight order.  At a node
    (index i, used weight u, value val) the fractional-knapsack bound
    over the remaining items is read off exact integer prefix sums
    with one bisect: items i..q-2 fit whole, item q-1 is fractional.
    The bound is compared in exact integers, with a safety margin
    err: the float sort can misorder two items whose true ratios
    agree to within float rounding, which can only lower the computed
    fractional value, by at most W * max_ratio * 2**-52 or so; err
    covers that several times over, so a prune never discards a
    branch that could beat the incumbent.  Returns None early when
    err would be large next to the item values (pruning would be
    crippled there anyway; the caller then uses DP / MITM).
    """
    order = sorted(items, key=lambda p: p[1] / p[0], reverse=True)
    n = len(order)
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    max_ratio = 0.0
    max_v = 0
    for i, (w, v) in enumerate(order):
        pw[i + 1] = pw[i] + w
        pv[i + 1] = pv[i] + v
        r = v / w
        if r > max_ratio:
            max_ratio = r
        if v > max_v:
            max_v = v
    # Safety margin (value units) for the float sort order, plus 2
    # for float rounding in the margin itself.  Skip B&B when the
    # margin would dwarf the item values.
    err = int(W * max_ratio * 1e-15) + 2
    if err > max(10, max_v):
        return None
    # Greedy incumbent: take in efficiency order while it fits.
    best = 0
    used = 0
    for w, v in order:
        if used + w <= W:
            used += w
            best += v
    if max_v > best:
        best = max_v
    nodes = 0
    stack = [(0, 0, 0)]
    while stack:
        i, u, val = stack.pop()
        nodes += 1
        if nodes > budget:
            return None
        if i >= n:
            if val > best:
                best = val
            continue
        rem = W - u
        # q: first prefix index with pw[q] > pw[i] + rem, so items
        # i..q-2 fit whole and item q-1 is the fractional one.
        q = bisect_right(pw, pw[i] + rem, i, n + 1)
        if q - 1 >= n:
            tot = val + pv[n] - pv[i]
            if tot > best:
                best = tot
            continue
        part = q - 1
        w_p, v_p = order[part]
        pvfit = pv[part] - pv[i]
        pwfit = pw[part] - pw[i]
        # Prune iff fractional bound + margin <= best (exact ints).
        if ((val + pvfit) * w_p + (rem - pwfit) * v_p + err * w_p
                <= best * w_p):
            continue
        w, v = order[i]
        stack.append((i + 1, u, val))
        if u + w <= W:
            stack.append((i + 1, u + w, val + v))
    return best


def prune_weight_groups(items, W):
    """Keep, per weight w, only the floor(W/w) highest-value items.

    Exact: at most floor(W/w) items of weight w can fit in any
    feasible set, so a dropped item can always be swapped for a kept
    one of the same weight with at least its value.  Returns the kept
    items plus their total weight and value."""
    groups = {}
    for w, v in items:
        g = groups.get(w)
        if g is None:
            groups[w] = [v]
        else:
            g.append(v)
    kept = []
    total_w = 0
    total_v = 0
    for w, vs in groups.items():
        k = W // w
        if len(vs) > k:
            vs = heapq.nlargest(k, vs)
        for v in vs:
            kept.append((w, v))
            total_w += w
            total_v += v
    return kept, total_w, total_v


def solve_one(items, W, total_w, total_v):
    """items: usable (weight <= W) items with value > 0."""
    n = len(items)
    if n == 0 or W == 0:
        return 0
    if total_w <= W:
        return total_v
    if W <= PRUNE_MAX_W and n > PRUNE_MIN_RATIO * W:
        items, total_w, total_v = prune_weight_groups(items, W)
        n = len(items)
        if n == 0:
            return 0
        if total_w <= W:
            return total_v
    cap_cells = n * (W + 1) if W <= 2000000 else INF
    val_cells = n * (total_v + 1) if total_v <= 2000000 else INF
    if cap_cells <= DP_CELL_LIMIT or val_cells <= DP_CELL_LIMIT:
        if cap_cells <= val_cells:
            items.sort()
            return dp_capacity(items, W)
        items.sort(key=lambda p: p[1])
        return dp_value(items, W, total_v)
    # Large DP either way: try branch and bound under a node budget.
    r = branch_and_bound(items, W)
    if r is not None:
        return r
    if n <= 34:
        return mitm(items, W)
    if cap_cells <= val_cells and cap_cells <= 2000000:
        items.sort()
        return dp_capacity(items, W)
    if val_cells <= 2000000:
        items.sort(key=lambda p: p[1])
        return dp_value(items, W, total_v)
    # Should not happen: the rules guarantee one of the four bounds.
    return pareto_dp(items, W)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for f in os.listdir(in_dir):
        if f.endswith(".in"):
            name = f
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        if n == 0 or W == 0:
            if n:
                pos += 2 * n
            out.append("0")
            continue
        items = []
        append = items.append
        total_w = 0
        total_v = 0
        for _ in range(n):
            w = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if w <= W and v > 0:
                append((w, v))
                total_w += w
                total_v += v
        out.append(str(solve_one(items, W, total_w, total_v)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(out))
        fh.write("\n")


if __name__ == "__main__":
    main()
