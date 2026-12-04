"""Posterior predictive season forecasts for an against-the-spread pick'em pool."""

import argparse
import datetime as dt
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit, gammaln, logsumexp, ndtr, ndtri, xlogy
from scipy.stats import rankdata

PRIOR = 272
KAPPA = 10
SEED = 272


def posterior(wins, losses, strength):
    k = np.arange(strength + 1)
    grid = k / strength
    log_prior = gammaln(strength + 1) - gammaln(k + 1) - gammaln(strength - k + 1)
    weights = log_prior + xlogy(wins, grid) + xlogy(losses, 1 - grid)
    mass = np.exp(weights - logsumexp(weights))
    mean = float(mass @ grid)
    variance = float(mass @ ((grid - mean) ** 2))
    bounds = grid[np.searchsorted(mass.cumsum(), [0.025, 0.975])]
    return {
        "wins": int(wins),
        "losses": int(losses),
        "mean": mean,
        "variance": variance,
        "sd": variance**0.5,
        "interval": bounds.tolist(),
        "aboveHalf": float(mass[grid > 0.5].sum()),
        "mass": mass.tolist(),
    }


def agreement_probability(a, b, rho):
    """Integrate the bivariate normal density w.r.t. correlation from independence."""
    x, y = ndtri([a, b])

    def density(r):
        v = 1 - r * r
        return np.exp(-(x * x - 2 * r * x * y + y * y) / (2 * v)) / (2 * np.pi * np.sqrt(v))

    return a * b + (1 - a) * (1 - b) + 2 * quad(density, 0, rho, epsabs=1e-8)[0]


def fit_dependence(picks, means, kappa):
    home, away = (picks == 1).astype(int), (picks == 0).astype(int)
    known = home + away
    n = known.T @ known
    matches = home.T @ home + away.T @ away
    baseline = np.outer(means, means) + np.outer(1 - means, 1 - means)
    target = (matches + kappa * baseline) / (n + kappa)
    np.fill_diagonal(target, 1)
    corr = np.eye(len(means))
    pairs = list(itertools.combinations(range(len(means)), 2))
    fallback = False
    try:
        for i, j in pairs:
            if not n[i, j]:
                continue

            def error(r, a=means[i], b=means[j], desired=target[i, j]):
                return agreement_probability(a, b, r) - desired

            lo, hi = -0.995, 0.995
            r = lo if error(lo) >= 0 else hi if error(hi) <= 0 else brentq(error, lo, hi)
            corr[i, j] = corr[j, i] = r
        # Shrink toward identity enough for a stable Cholesky factor, keeping unit variances.
        bottom = np.linalg.eigvalsh(corr)[0]
        weight = min(0.99, 0.999 / (1 - bottom)) if bottom < 1 else 0.99
        corr = weight * corr + (1 - weight) * np.eye(len(means))
        np.linalg.cholesky(corr)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        corr = np.eye(len(means))
        fallback = True
    fitted = np.eye(len(means))
    for i, j in pairs:
        fitted[i, j] = fitted[j, i] = agreement_probability(means[i], means[j], corr[i, j])
    return {
        "common": n.tolist(),
        "matches": matches.tolist(),
        "adjusted": target.tolist(),
        "correlation": corr.tolist(),
        "fitted": fitted.tolist(),
    }, fallback


def game_draw(rng, thresholds, picks, corr, factor, independent):
    """Draw a single covering side per season and the corresponding selections."""
    batch, size = thresholds.shape
    known = np.flatnonzero(picks >= 0)
    if len(known) <= 1 or independent:
        z = rng.standard_normal((batch, size))
        correct = (z if independent else z @ factor.T) <= thresholds
        if len(known) == 1:
            side = np.where(correct[:, known[0]], picks[known[0]], 1 - picks[known[0]])
        elif len(known):
            p = ndtr(thresholds[:, known])
            with np.errstate(divide="ignore"):
                home = np.log(np.where(picks[known] == 1, p, 1 - p)).sum(axis=1)
                away = np.log(np.where(picks[known] == 0, p, 1 - p)).sum(axis=1)
            if np.any(np.isneginf(home) & np.isneginf(away)):
                raise ValueError("Known selections have zero probability under these abilities")
            side = rng.random(batch) < expit(home - away)
        else:
            side = rng.random(batch) < 0.5
        selections = np.where(correct, side[:, None], 1 - side[:, None])
        selections[:, known] = picks[known]
        return side, selections

    # Sequential truncated-normal importance sampling (GHK). Propose both possible
    # covering sides, then resample a latent draw by its Gaussian rectangle weight.
    order = np.r_[known, np.flatnonzero(picks < 0)]
    lower = np.linalg.cholesky(corr[np.ix_(order, order)])
    candidates = 64
    sides = np.arange(candidates) % 2
    latent = np.empty((batch, candidates, len(known)))
    weights = np.zeros((batch, candidates))
    for j, player in enumerate(known):
        center = latent[:, :, :j] @ lower[j, :j]
        cut = (thresholds[:, player, None] - center) / lower[j, j]
        correct = sides == picks[player]
        prob = ndtr(np.where(correct, cut, -cut))
        with np.errstate(divide="ignore"):
            weights += np.log(prob)
        u = np.maximum(np.finfo(float).tiny, rng.random(prob.shape) * prob)
        latent[:, :, j] = np.where(correct, ndtri(u), -ndtri(u))
    normalizer = logsumexp(weights, axis=1, keepdims=True)
    if not np.isfinite(normalizer).all():
        raise ValueError("Known selections have zero probability under these abilities")
    weights = np.exp(weights - normalizer)
    chosen = (rng.random((batch, 1)) > weights.cumsum(axis=1)).sum(axis=1).clip(max=candidates - 1)
    side = sides[chosen]
    selections = np.broadcast_to(picks, (batch, size)).copy()
    unknown = order[len(known) :]
    if len(unknown):
        free = np.column_stack(
            (latent[np.arange(batch), chosen], rng.standard_normal((batch, len(unknown))))
        )
        correct = (free @ lower[len(known) :].T) <= thresholds[:, unknown]
        selections[:, unknown] = np.where(correct, side[:, None], 1 - side[:, None])
    return side, selections


def season_order(wins, weekly_titles, last_game_wins):
    # Each secondary count is between 0 and 18. Base 19 preserves lexicographic order.
    return (wins * 19 + weekly_titles) * 19 + last_game_wins


def describe(values):
    # Work one player at a time so quantiles need only one season-count-sized copy.
    columns = [np.percentile(column, [5, 50, 95]) for column in values.T]
    low, median, high = np.array(columns).T
    return {
        "mean": [float(column.mean(dtype=np.float64)) for column in values.T],
        "sd": [float(column.std(dtype=np.float64)) for column in values.T],
        "median": median.tolist(),
        "low": low.tolist(),
        "high": high.tolist(),
    }


def simulate(abilities, corr, weekly, monday, titles, future, counts, seed, independent):
    rng = np.random.default_rng(seed)
    size = len(abilities)
    factor = np.linalg.cholesky(corr)
    mass = np.array([a["mass"] for a in abilities])
    grid = np.linspace(0, 1, mass.shape[1])
    n = max(counts)
    scores = np.empty((n, size), np.int16)
    ranks = np.empty((n, size), np.float32)
    prize_sum = np.zeros(size)
    first_count = np.zeros(size, int)
    sole_count = np.zeros(size, int)
    totals = {k: np.zeros((size, size), int) for k in ("catch", "overtake", "ahead", "tie")}
    leads = {k: np.zeros(size, int) for k in ("everFirst", "everSole")}
    results = {}
    done = 0
    for target in sorted(counts):
        while done < target:
            b = min(512, target - done)
            thresholds = np.column_stack([ndtri(rng.choice(grid, b, p=m)) for m in mass])
            score = np.tile(weekly.sum(axis=0), (b, 1))
            week_wins = np.tile(titles, (b, 1))
            monday_wins = np.tile(monday, (b, 1))
            caught = np.zeros((b, size, size), bool)
            passed = np.zeros_like(caught)
            ever_first = np.zeros_like(score, bool)
            ever_sole = np.zeros_like(ever_first)
            for week, games in itertools.groupby(future, key=lambda g: g[0]):
                week_score = np.tile(weekly[week], (b, 1))
                last_win = np.zeros_like(week_score)
                for _, group in itertools.groupby(games, key=lambda g: g[1]):
                    for _, _, picks, is_last in group:
                        side, selection = game_draw(rng, thresholds, picks, corr, factor, independent)
                        points = selection == side[:, None]
                        score += points
                        week_score += points
                        if is_last:
                            last_win = points
                            monday_wins += points
                    caught |= score[:, :, None] >= score[:, None, :]
                    passed |= score[:, :, None] > score[:, None, :]
                    first = score == score.max(axis=1, keepdims=True)
                    ever_first |= first
                    ever_sole |= first & (first.sum(axis=1, keepdims=True) == 1)
                weekly_key = 2 * week_score + last_win
                # Future Monday total predictions/scores are unknown. Break residual
                # weekly ties uniformly before applying the actual season tiebreaks.
                best = weekly_key == weekly_key.max(axis=1, keepdims=True)
                winner = np.argmax(np.where(best, rng.random(best.shape), -1), axis=1)
                week_wins[np.arange(b), winner] += 1
            score_key = season_order(score, week_wins, monday_wins)
            winners = score_key == score_key.max(axis=1, keepdims=True)
            prize_sum += (winners / winners.sum(axis=1, keepdims=True)).sum(axis=0)
            first = score == score.max(axis=1, keepdims=True)
            first_count += first.sum(axis=0)
            sole_count += (first & (first.sum(axis=1, keepdims=True) == 1)).sum(axis=0)
            ranks[done : done + b] = rankdata(-score, method="average", axis=1)
            scores[done : done + b] = score
            for k, v in [
                ("catch", caught),
                ("overtake", passed),
                ("ahead", score[:, :, None] > score[:, None, :]),
                ("tie", score[:, :, None] == score[:, None, :]),
            ]:
                totals[k] += v.sum(axis=0)
            leads["everFirst"] += ever_first.sum(axis=0)
            leads["everSole"] += ever_sole.sum(axis=0)
            done += b
        observed = scores[:done]
        final_ranks = ranks[:done]
        results[str(target)] = dict(
            wins=describe(observed),
            rank=describe(final_ranks),
            outright=(sole_count / done).tolist(),
            first=(first_count / done).tolist(),
            top3=(final_ranks <= 3).mean(axis=0).tolist(),
            top5=(final_ranks <= 5).mean(axis=0).tolist(),
            prize=(prize_sum / done).tolist(),
            **{k: (v / done).tolist() for k, v in (leads | totals).items()},
        )
    return results


def forecast(pool, runs=(20_000, 100_000, 1_000_000), seed=SEED, strength=PRIOR, kappa=KAPPA):
    """Estimate skills and simulate the remaining schedule from a graded pool."""
    if not runs or min(runs) < 1 or strength < 2 or kappa <= 0:
        raise ValueError("Runs and smoothing must be positive and prior strength at least two")
    players = pool["players"]
    index = {player: i for i, player in enumerate(players)}
    if not players or len(index) != len(players):
        raise ValueError("Player IDs must be nonempty and unique")
    size = len(players)
    weekly = np.zeros((19, size), dtype=int)
    losses = np.zeros(size, dtype=int)
    last_wins = np.zeros(size, dtype=int)
    titles = np.zeros(size, dtype=int)
    past, future = [], []
    last_games, game_ids, weeks = set(), set(), set()
    for game in pool["games"]:
        week = game["week"]
        if week not in range(1, 19) or game["id"] in game_ids:
            raise ValueError("Use weeks 1 to 18 and unique game IDs")
        game_ids.add(game["id"])
        weeks.add(week)
        kickoff = dt.datetime.fromisoformat(game["kickoff"].replace("Z", "+00:00"))
        if kickoff.utcoffset() is None:
            raise ValueError("Kickoff requires a time zone")
        last = game.get("last", False)
        if last:
            if week in last_games:
                raise ValueError(f"Multiple last games in week {week}")
            last_games.add(week)
        picks = np.full(size, -1, dtype=np.int8)
        for player, side in game["picks"].items():
            if side not in ("home", "away") or player not in index:
                raise ValueError(f"Invalid pick for {player} in {game['id']}")
            picks[index[player]] = int(side == "home")
        cover = game["cover"]
        if cover is None:
            future.append((week, kickoff, picks, last))
            continue
        if cover not in ("home", "away", "push"):
            raise ValueError(f"Invalid covering side in {game['id']}")
        past.append(picks)
        if cover != "push":
            correct = picks == int(cover == "home")
            weekly[week] += correct
            losses += (picks >= 0) & ~correct
            if last:
                last_wins += correct
    if weeks != last_games:
        raise ValueError("Mark one last game per scheduled week")
    finished = weeks - {game[0] for game in future}
    winners = pool["completed_week_winners"]
    if set(winners) != {str(w) for w in finished}:
        raise ValueError("Supply the official winners for every completed week")
    for names in winners.values():
        if not names or len(set(names)) != len(names) or not set(names) <= index.keys():
            raise ValueError("Invalid completed week winners")
        for player in names:
            titles[index[player]] += 1
    future.sort(key=lambda game: (game[0], game[1]))
    abilities = [posterior(w, l, strength) for w, l in zip(weekly.sum(axis=0), losses)]
    history = np.asarray(past).reshape(-1, size)
    pairs, fallback = fit_dependence(history, np.array([a["mean"] for a in abilities]), kappa)
    counts = sorted(set(runs))
    return {
        "players": players, "completed": len(past), "remaining": len(future),
        "prior": strength, "kappa": kappa, "seed": seed, "abilities": abilities,
        "pairs": pairs, "fallback": fallback,
        "currentRank": rankdata(-season_order(weekly.sum(axis=0), titles, last_wins), method="min").tolist(),
        "models": {
            model: simulate(abilities, np.array(pairs["correlation"]), weekly, last_wins,
                            titles, future, counts, seed, model == "baseline" or fallback)
            for model in ("baseline", "copula")
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, help="Pool JSON file")
    cli.add_argument("--output", type=Path, default=Path("forecast-output.json"))
    cli.add_argument("--runs", type=int, nargs="+", default=[20_000, 100_000, 1_000_000])
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--prior", type=int, default=PRIOR)
    cli.add_argument("--kappa", type=float, default=KAPPA)
    args = cli.parse_args()
    if args.input.resolve() == args.output.resolve():
        cli.error("Choose different input and output files")
    result = forecast(json.loads(args.input.read_text()), args.runs, args.seed, args.prior, args.kappa)
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
    checkpoint = str(max(args.runs))
    print(f"{int(checkpoint):,} simulations per model. Prize share after tiebreakers:")
    for i, player in enumerate(result["players"]):
        base = result["models"]["baseline"][checkpoint]["prize"][i]
        copula = result["models"]["copula"][checkpoint]["prize"][i]
        print(f"{player:16}  independent {base:6.1%}  copula {copula:6.1%}")
