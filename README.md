# Are Lichess ratings calibrated?

If a rating system says a player has a 70% chance to win, does that player win about 70% of the time? I tested this on 300,000 rated blitz games from Lichess.

## Result

- The standard Elo formula (Model A) is **overconfident**: favorites win less often than it predicts. On December 2016 games its average gap between predicted and actual score was 3.0 percentage points, and the largest gap was 6.3. For the biggest favorites, Elo said 97% and the favorites actually scored about 93%.
- A logistic model with two fitted parameters (Model B) is much closer: average gap 0.3 points on December.
- **Test on unseen data:** I locked away 300,000 January 2017 games and opened them once, at the end, with nothing refitted. Model B's average gap was 0.34 points, against 2.88 for the Elo formula.

| | December (training) | January (locked test) |
|---|---|---|
| Model A average gap | 3.02 pts | 2.88 pts |
| Model B average gap | 0.32 pts | 0.34 pts |
| Model A largest gap | 6.31 pts | 6.55 pts |
| Model B largest gap | 1.64 pts | 2.98 pts |
| Model A score per game (log10) | -0.27581 | -0.27970 |
| Model B score per game (log10) | -0.27407 | -0.27820 |

My guess before seeing any results was "I'm 80% sure the standard formula is within 1 percentage point of the truth." It was wrong. The guesses and results are in `my_guess.txt`.

## The model

Each game is a weighted coin flip. White scores 1 for a win, 0.5 for a draw and 0 for a loss, and the weight depends on d, White's rating minus Black's.

- **Model A:** P(White scores) = 1 / (1 + 10^(-d/400)). Nothing is fitted.
- **Model B:** P(White scores) = sigmoid(a + b * d), fitted on December by maximizing the log10 likelihood. The fitted values are a = 0.0633 (White's first-move edge, about 14 rating points) and b = 0.00449, which is 0.78 times the Elo slope.

## Limits

- Blitz only, and one training month plus one test month.
- I used the first 300,000 blitz games in each file, not a random sample.
- Draws count as half a point, and new accounts with unreliable ratings were not removed.
- Model B's largest single gap grew on January (1.64 to 2.98 points). I did not investigate why and did not refit.
- Lichess uses the Glicko-2 rating system, not plain Elo. Why the gaps appear is an untested idea.

## Files

- `extract.py`: reads a Lichess PGN file and writes a small CSV of ratings and results
- `analyze.py`: first look at the December data
- `make_data.py`: fits the models and writes `data.json` for the website
- `open_test.py`: the one-time test on the locked January file
- `train_blitz.csv`, `LOCKED/test_blitz.csv`: extracted December and January games
- `starter/app/`: the React website (`App.tsx`)

The raw `.pgn` files are about 9 GB, so they are not in this repository.

## Rerun it

1. Download the December 2016 and January 2017 standard rated files from https://database.lichess.org/
2. `py extract.py dec.pgn train_blitz.csv blitz 300000`
3. `py extract.py jan.pgn test_blitz.csv blitz 300000`, then move that file into a folder called `LOCKED`
4. `py make_data.py`, then `py open_test.py` (open the test only once)

## Data

Lichess open database, https://database.lichess.org/ (check the license shown on that page).

## AI use

I used Claude to help write the code. I chose the question, the time control, the months and the locked test set, wrote my guesses, and ran every script myself.