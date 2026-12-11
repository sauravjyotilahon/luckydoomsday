#!/usr/bin/env python3
"""
Snakes & Ladders with Decisions -- 3 players, EXACTLY SOLVED.

Rules (no tokens, 20 squares, start = square 0, win = land exactly on 20):
  * Roll a die, then CHOOSE: move forward by the roll, or backward by it.
  * Ladders lift you, snakes drop you (applied to the square you land on).
  * BUMP:   landing on a rival sends that rival back to the start.
  * BOUNCE: overshooting square 20 reflects you backward by the excess.

Solution concept ("max^n" / Markov-perfect equilibrium):
  every player maximizes THEIR OWN probability of winning. Ties are broken by
  the move that minimizes the strongest rival's chance. A position's value is
  a vector (win chance of mover, of next player, of the player after).

  V(s) = (1/6) * sum_over_rolls  value_vector_of_the_mover's_best_move

The solver does value iteration to convergence, then PROVES the result by
computing a best response for one player against the other two and checking
that no deviation gains anything (to ~1e-9).

Run:
  python snakes_ladders_3p_solved.py            solve, verify, print report (~80 s)
  python snakes_ladders_3p_solved.py --play     play against two solved AIs
                                                (first run solves, ~20-40 s, and
                                                saves the answer; later runs start
                                                almost instantly)
"""
import itertools
import json
import os
import random
import sys

# ----------------------------------------------------------------- game setup
N = 20
SNAKES = {19: 7, 16: 6, 15: 4, 12: 3}
LADDERS = {2: 8, 5: 13, 9: 17}
DIE = range(1, 7)
EPS = 1e-12


def bounce(pos):
    return pos if pos <= N else N - (pos - N)


def resolve(pos):
    return LADDERS.get(pos, SNAKES.get(pos, pos))


def legal_moves(me, roll):
    moves = [("forward", bounce(me + roll))]
    if me - roll >= 0:
        moves.append(("backward", me - roll))
    return moves


def apply(state, target):
    """
    state = (mover, next, next-next) squares.
    Returns None if the move wins, else the new state from the NEXT mover's
    point of view: (their square, third player's, the old mover's).
    """
    a, b, c = state
    final = resolve(target)
    if final == N:
        return None
    if final > 0:
        if b == final:
            b = 0
        if c == final:
            c = 0
    return (b, c, final)


def vec_after(V, state, target):
    """Value vector in (mover, next, next-next) order after playing `target`."""
    nxt = apply(state, target)
    if nxt is None:
        return (1.0, 0.0, 0.0)
    w = V[nxt]                      # ordered (new mover=b, c, a)
    return (w[2], w[0], w[1])       # reorder to (a, b, c)


def pick(V, state, roll):
    """Best (move_label, target, vector) for this roll: own win chance first,
    then minimise the strongest rival."""
    best = None
    for label, target in legal_moves(state[0], roll):
        vec = vec_after(V, state, target)
        key = (vec[0], -max(vec[1], vec[2]))
        if best is None or key[0] > best[0][0] + EPS or (
                abs(key[0] - best[0][0]) <= EPS and key[1] > best[0][1] + EPS):
            best = (key, (label, target, vec))
    return best[1]


# --------------------------------------------------------------------- solver
STATES = list(itertools.product(range(N), repeat=3))


def solve(tol=1e-13, max_iter=5000):
    V = {s: (0.0, 0.0, 0.0) for s in STATES}
    for it in range(1, max_iter + 1):
        delta = 0.0
        for s in STATES:
            tot = [0.0, 0.0, 0.0]
            for r in DIE:
                vec = pick(V, s, r)[2]
                tot[0] += vec[0] / 6
                tot[1] += vec[1] / 6
                tot[2] += vec[2] / 6
            delta = max(delta, max(abs(tot[k] - V[s][k]) for k in range(3)))
            V[s] = tuple(tot)
        if delta < tol:
            return V, it, delta
    return V, max_iter, delta


def policy_table(V):
    return {(s, r): pick(V, s, r)[:2] for s in STATES for r in DIE}


# ----------------------------------------------------------- equilibrium proof
def verify_equilibrium(V, pol, tol=1e-13, max_iter=5000):
    """
    Best-response check. Seat 0 is free to play ANY strategy; seats 1 and 2
    follow the solved policy. We solve seat 0's optimisation problem exactly
    (an ordinary single-player MDP) and compare it with V. If the largest gap
    is ~0, nobody can gain by deviating, so the solution is an exact equilibrium
    (the game is symmetric, so seat 0 stands for all seats).
    Returns the largest gain a deviator could achieve.
    """
    keys = [(p, t) for p in STATES for t in range(3)]
    W = {k: 0.0 for k in keys}

    def step(p, t, target):
        """Absolute-seat transition: returns winner or new positions."""
        final = resolve(target)
        if final == N:
            return t, None
        q = list(p)
        if final > 0:
            for j in range(3):
                if j != t and q[j] == final:
                    q[j] = 0
        q[t] = final
        return None, tuple(q)

    for it in range(max_iter):
        delta = 0.0
        for p, t in keys:
            total = 0.0
            rel = (p[t], p[(t + 1) % 3], p[(t + 2) % 3])
            for r in DIE:
                if t == 0:                               # the deviator optimises
                    best = 0.0
                    for _, target in legal_moves(p[0], r):
                        win, np_ = step(p, t, target)
                        q = (1.0 if win == 0 else 0.0) if win is not None else W[(np_, 1)]
                        best = max(best, q)
                    total += best / 6
                else:                                    # others follow the solution
                    _, target = pol[(rel, r)]
                    win, np_ = step(p, t, target)
                    q = (0.0 if win is not None else W[(np_, (t + 1) % 3)])
                    total += q / 6
            delta = max(delta, abs(total - W[(p, t)]))
            W[(p, t)] = total
        if delta < tol:
            break
    gap = 0.0
    for p, t in keys:
        rel = (p[t], p[(t + 1) % 3], p[(t + 2) % 3])
        gap = max(gap, abs(W[(p, t)] - V[rel][(0 - t) % 3]))
    return gap


# ------------------------------------------------------------------ simulation
def simulate(pols, games, seed=1, max_plies=3000):
    """pols[seat](state, roll) -> target. Returns win counts per seat."""
    rng = random.Random(seed)
    wins = [0, 0, 0]
    for g in range(games):
        pos = [0, 0, 0]
        t = 0
        for _ in range(max_plies):
            rel = (pos[t], pos[(t + 1) % 3], pos[(t + 2) % 3])
            target = pols[t](rel, rng.choice(DIE))
            final = resolve(target)
            if final == N:
                wins[t] += 1
                break
            if final > 0:
                for j in range(3):
                    if j != t and pos[j] == final:
                        pos[j] = 0
            pos[t] = final
            t = (t + 1) % 3
    return wins


# ------------------------------------------------------------- solution cache
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "solution_cache.json")
CACHE_KEY = [N, sorted(SNAKES.items()), sorted(LADDERS.items())]


def load_or_solve():
    """Load the saved solution if the board is unchanged; otherwise solve and save it."""
    try:
        with open(CACHE) as f:
            data = json.load(f)
        if data["key"] == json.loads(json.dumps(CACHE_KEY)):
            return {tuple(r[:3]): tuple(r[3:]) for r in data["rows"]}
    except (OSError, ValueError, KeyError):
        pass
    print("Solving the game (first run only)...")
    V, _, _ = solve()
    try:
        with open(CACHE, "w") as f:
            json.dump({"key": CACHE_KEY, "rows": [list(s) + list(v) for s, v in V.items()]}, f)
    except OSError:
        pass                                  # read-only folder: just skip saving
    return V


# ------------------------------------------------------------------------ play
def play(V):
    names = ["You", "Ada", "Ben"]
    pos = [0, 0, 0]
    t = 0
    print("Ladders:", LADDERS, " Snakes:", SNAKES, f" Win: land exactly on {N}")
    while True:
        rel = (pos[t], pos[(t + 1) % 3], pos[(t + 2) % 3])
        roll = random.choice(DIE)
        if t == 0:
            print(f"\nSquares: " + "  ".join(f"{n} {p}" for n, p in zip(names, pos)))
            opts = legal_moves(pos[0], roll)
            print(f"You rolled {roll}. Options (exact win chance for you after each):")
            for k, (label, target) in enumerate(opts, 1):
                vec = vec_after(V, rel, target)
                print(f"  {k}. {label} to {target} -> lands on {resolve(target)}"
                      f"   win chance {vec[0]:.1%}")
            while True:
                ans = input("Choose (q quits): ").strip().lower()
                if ans == "q":
                    return
                if ans.isdigit() and 1 <= int(ans) <= len(opts):
                    target = opts[int(ans) - 1][1]
                    break
        else:
            label, target, _ = pick(V, rel, roll)
            print(f"{names[t]} rolled {roll}: {label} to {target} "
                  f"-> lands on {resolve(target)}")
        final = resolve(target)
        if final == N:
            print(f"\n{names[t]} wins!")
            return
        for j in range(3):
            if j != t and pos[j] == final and final > 0:
                print(f"  {names[t]} bumps {names[j]} to the start!")
                pos[j] = 0
        pos[t] = final
        t = (t + 1) % 3


# ------------------------------------------------------------------------ main
if __name__ == "__main__":
    if "--play" in sys.argv:
        play(load_or_solve())
        sys.exit(0)
    print(f"Solving: 3 players, {N} squares, {len(STATES):,} positions...")
    V, iters, delta = solve()
    print(f"  converged in {iters} sweeps (final change {delta:.1e})")

    start = (0, 0, 0)
    v = V[start]
    print("\nWin chances from the start under equilibrium play")
    print(f"  1st player {v[0]:.4f}   2nd {v[1]:.4f}   3rd {v[2]:.4f}")
    print(f"  total = {sum(v):.12f}  (anything below 1 would mean games that never end)")
    worst = min(sum(x) for x in V.values())
    print(f"  smallest total over ALL positions = {worst:.12f}")

    pol = policy_table(V)
    print("\nVerifying equilibrium (best response for one player vs the solved other two)...")
    gap = verify_equilibrium(V, pol)
    print(f"  largest gain any deviation could achieve: {gap:.2e}")
    print("  => EXACT EQUILIBRIUM" if gap < 1e-9 else "  => NOT an equilibrium")

    pol_fn = lambda rel, roll: pol[(rel, roll)][1]
    naive_fn = lambda rel, roll: bounce(rel[0] + roll)
    games = 60000
    sim = simulate([pol_fn] * 3, games)
    print(f"\nSimulation check ({games:,} games, all three play the solution):")
    print("  empirical  " + "  ".join(f"{w / games:.4f}" for w in sim))
    print("  predicted  " + "  ".join(f"{x:.4f}" for x in v))

    sim2 = simulate([pol_fn, naive_fn, naive_fn], games, seed=2)
    print(f"\nSolved player vs two 'always forward' players (solved player moves first):")
    print(f"  solved player wins {sim2[0] / games:.1%}"
          f"  (the first seat's value vs equally-skilled rivals is {v[0]:.1%})")

    print("\nExample exact advice: you on 10, rivals on 5 and 14")
    for r in DIE:
        label, target, vec = pick(V, (10, 5, 14), r)
        print(f"  roll {r}: {label:<8} to {target:>2} -> lands on {resolve(target):>2}"
              f"   win chance {vec[0]:.3f}")

