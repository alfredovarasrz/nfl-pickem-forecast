# NFL pick'em season forecast

Estimate each player's probability of picking the NFL spread correctly and simulate the rest of a pool season. The two models use identical player skill posteriors. They differ in how often players win or lose the same game together.

## Run the synthetic example

With Python 3.10 or newer, run these commands from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python forecast.py examples/pool.json --runs 2000
```

The command prints each player's expected share of first prize under both models and writes the full results to `forecast-output.json`. Omitting `--runs` simulates one million seasons per model and records checkpoints at 20,000 and 100,000. Use `--seed` to reproduce a run in the same environment. Run the tests with `python -m unittest -v`.

## Models

For each player, skill is the probability of making a correct against-the-spread pick. The prior is discrete: skill equals K / 272, where K has a Binomial(272, 0.5) distribution. The likelihood is proportional to skill raised to the number of wins times (1 − skill) raised to the number of losses. Pushes and missing historical picks do not count toward either total. The output includes the full posterior, mean, 95% equal-tail credible interval and probability skill exceeds 50%. The prior strength can be changed with `--prior`.

For each simulated season, both models sample one skill value per player and hold it fixed through the remaining games. Each game has one covering side shared by all players. Already-submitted picks are fixed. With no known picks, each side is equally likely to cover. Future pushes are not modeled.

- **Independent baseline.** Before conditioning on submitted picks, players' correctness indicators are independent given their sampled skills.
- **Gaussian copula.** For each pair, estimate how often the players selected the same side in completed games where both submitted a pick. Smooth this rate toward the independent model's agreement rate using 10 equivalent games by default (`--kappa`). Fit latent Gaussian correlations and shrink the matrix toward identity for numerical stability. For games with multiple known picks, approximate the conditional distribution by importance sampling. The output flags any fallback to independence.

## Inputs and scoring

`examples/pool.json` is a fictional three-week season. Supply the full remaining schedule when forecasting your own pool. Supported weeks are 1 through 18.

| Field | Meaning |
| --- | --- |
| `players` | Unique player IDs. All per-player output arrays use this order. |
| `games` | One row per game. Supply a unique ID, week, kickoff timestamp with time zone and a picks mapping from player ID to `home` or `away`. Omit a player whose pick is unknown. |
| `cover` | The graded outcome against the spread: `home`, `away`, `push`, or JSON `null` for unfinished games. |
| `last` | Mark exactly one game per week as the pool's designated last-game tiebreaker. |
| `completed_week_winners` | Map each completed week to its official weekly winner IDs. This preserves historical tiebreak decisions. |

Season prize share is determined by total correct picks, then weekly titles, then correct picks on the designated last game. Remaining season ties split equally. For simulated weeks, ties on weekly points go to a player who got the last game right. Residual weekly ties are broken uniformly because participants' tiebreak score predictions are unknown.

## Reading the output

`first` counts finishing first on points, including ties. `outright` counts sole first on points. `prize` gives the expected share after applying the season tiebreakers. Rank summaries use average rank for tied scores. For any pair of players, `ahead[i][j]` is the probability player i finishes with more points than player j. The synthetic example illustrates how forecasts differ. Out-of-sample predictive performance has not been evaluated here.
