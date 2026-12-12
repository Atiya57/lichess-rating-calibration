import {useMemo, useState} from 'react';
import {CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts';
import data from './chess_data.json';
import test from './chess_test.json';

type Bin = {n: number; predicted: number; observed: number; ci95: number};
type Which = 'elo' | 'fit';

const meta = data.meta;
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const scorePerGame = (logLoss: number) => -logLoss / Math.LN10; // log10 likelihood per game

/** Average gap: the average of |observed - predicted| over the bins, weighted by games. */
function averageGap(bins: Bin[]): number {
  const total = bins.reduce((s, b) => s + b.n, 0);
  return bins.reduce((s, b) => s + b.n * Math.abs(b.observed - b.predicted), 0) / total;
}
function largestGap(bins: Bin[]): number {
  return Math.max(...bins.map(b => Math.abs(b.observed - b.predicted)));
}
const pct = (x: number, digits = 1) => (100 * x).toFixed(digits) + '%';

const box = {border: '1px solid #767676', borderRadius: 8, padding: 12, margin: '12px 0'};

export default function App() {
  const bins: Record<Which, Bin[]> = {elo: data.elo_reliability, fit: data.fit_reliability};
  const [which, setWhich] = useState<Which>('elo');
  const [gap, setGap] = useState(0);

  const eloP = sigmoid(meta.elo_slope * gap);
  const fitP = sigmoid(meta.fit_a + meta.fit_b * gap);
  const seen = data.by_gap.find(r => r.gap === gap);

  const chart = useMemo(
    () =>
      bins[which].map(b => ({
        predicted: Number((100 * b.predicted).toFixed(1)),
        observed: Number((100 * b.observed).toFixed(1)),
        perfect: Number((100 * b.predicted).toFixed(1)),
      })),
    [which],
  );

  const slopeRatio = meta.fit_b / meta.elo_slope;
  const scale = Math.LN10 / meta.fit_b;
  const whiteEdge = meta.fit_a / meta.fit_b;

  return (
    <main style={{fontFamily: 'system-ui, sans-serif', fontSize: 18, maxWidth: 800, margin: '24px auto', padding: 16, lineHeight: 1.5}}>
      <h1 style={{fontSize: 30}}>Are Lichess ratings calibrated?</h1>
      <p>
        If a rating system says a player has a 70% chance to win, does that player win about 70% of the time? I tested
        this on {meta.games.toLocaleString()} rated blitz games from Lichess (December 2016).
      </p>

      <section style={box}>
        <h2 style={{fontSize: 22, marginTop: 0}}>My guess, written before I saw any results</h2>
        <p style={{marginBottom: 0}}>
          "I'm 80% sure the standard formula is within 1 percentage point of the truth." That guess was wrong: the
          largest gap on the December data was {(100 * largestGap(bins.elo)).toFixed(1)} percentage points.
        </p>
      </section>

      <h2 style={{fontSize: 22}}>The model's story</h2>
      <p>
        Each game is a weighted coin flip. White scores 1 for a win, 0.5 for a draw and 0 for a loss. The weight
        depends on d, White's rating minus Black's rating. Two models:
      </p>
      <ul>
        <li>
          <strong>Model A (standard Elo formula, nothing fitted):</strong> P(White scores) = 1 / (1 + 10^(−d/400)).
        </li>
        <li>
          <strong>Model B (logistic regression with two parameters):</strong> P(White scores) = σ(a + b·d). The
          parameter a is White's first-move edge, and b is how much each rating point counts. I found a and b by
          maximizing the score on the December games.
        </li>
      </ul>

      <h2 style={{fontSize: 22}}>Try it: what does a rating gap mean?</h2>
      <label htmlFor="gap" style={{display: 'block'}}>
        Rating gap d (White minus Black): <strong>{gap}</strong>
      </label>
      <input
        id="gap"
        type="range"
        min={-500}
        max={500}
        step={50}
        value={gap}
        onChange={e => setGap(Number(e.target.value))}
        style={{width: '100%'}}
      />
      <ul>
        <li>Model A predicts White scores {pct(eloP)}.</li>
        <li>Model B predicts White scores {pct(fitP)}.</li>
        <li>
          {seen
            ? `In the December games with this gap (${seen.n.toLocaleString()} games), White actually scored ${pct(seen.observed)}.`
            : 'There are too few December games with this gap to say what really happened.'}
        </li>
      </ul>

      <h2 style={{fontSize: 22}}>Calibration: predicted vs. what happened</h2>
      <p>
        I grouped the games by predicted chance and compared it with the real average score. A calibrated model
        follows the dashed line. Below it means overconfident for the favorite.
      </p>
      <div role="group" aria-label="Choose a model" style={{display: 'flex', gap: 8, margin: '8px 0'}}>
        {(['elo', 'fit'] as Which[]).map(w => (
          <button
            key={w}
            type="button"
            aria-pressed={which === w}
            onClick={() => setWhich(w)}
            style={{
              fontSize: 18,
              padding: '8px 14px',
              borderRadius: 8,
              border: '2px solid #1a56b0',
              background: which === w ? '#1a56b0' : '#ffffff',
              color: which === w ? '#ffffff' : '#1a56b0',
              cursor: 'pointer',
            }}
          >
            {w === 'elo' ? 'Model A: Elo formula' : 'Model B: fitted'}
          </button>
        ))}
      </div>
      <div
        role="img"
        aria-label={`Reliability chart for ${which === 'elo' ? 'Model A' : 'Model B'}: observed score against predicted chance, with a dashed line for perfect calibration. The average gap is ${pct(averageGap(bins[which]))}.`}
        style={{width: '100%', height: 360, marginTop: 8}}
      >
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chart} margin={{top: 8, right: 16, bottom: 40, left: 16}}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis
              dataKey="predicted"
              type="number"
              domain={[0, 100]}
              tick={{fontSize: 16}}
              label={{value: 'predicted chance (%)', position: 'insideBottom', offset: -28, fontSize: 16}}
            />
            <YAxis
              domain={[0, 100]}
              tick={{fontSize: 16}}
              label={{value: 'actual score (%)', angle: -90, position: 'insideLeft', fontSize: 16}}
            />
            <Tooltip />
            <Legend verticalAlign="top" wrapperStyle={{fontSize: 16}} />
            <Line name="actual" dataKey="observed" stroke="#1a56b0" strokeWidth={3} dot={{r: 4}} isAnimationActive={false} />
            <Line name="perfectly calibrated" dataKey="perfect" stroke="#6b6b6b" strokeDasharray="6 4" dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <h2 style={{fontSize: 22}}>Results on the December (training) games</h2>
      <ul>
        <li>
          <strong>Average gap:</strong> Model A {pct(averageGap(bins.elo))}, Model B {pct(averageGap(bins.fit))}.
          Largest single gap: Model A {pct(largestGap(bins.elo))}, Model B {pct(largestGap(bins.fit))}.
        </li>
        <li>
          <strong>Score per game (log10, higher is better):</strong> Model A {scorePerGame(meta.logloss_elo).toFixed(4)},
          Model B {scorePerGame(meta.logloss_fit).toFixed(4)}.
        </li>
        <li>
          Fitted b is {slopeRatio.toFixed(2)} times the Elo slope, so on Lichess a rating gap means less than the
          Elo formula assumes. It acts like a scale of about {Math.round(scale)} points instead of 400. The
          favorite is overconfident under Model A.
        </li>
        <li>
          White's first-move edge, a / b, is worth about {whiteEdge.toFixed(0)} rating points. White's average
          score is {pct(meta.avg_white_score)}.
        </li>
      </ul>
      <p>
        Careful: Model B was fitted on these same games, so it was always going to look good here. The real test
        is on games it has never seen.
      </p>

      <section style={box}>
        <h2 style={{fontSize: 22, marginTop: 0}}>The test: January 2017 games the model never saw</h2>
        <p>
          I locked away {test.meta.games_test.toLocaleString()} January games and opened them once, at the end. Both
          models were fixed on December, and nothing was refitted.
        </p>
        <ul>
          <li>
            <strong>Average gap:</strong> Model A {pct(test.summary.january_elo.avg_gap)}, Model B{' '}
            {pct(test.summary.january_fit.avg_gap)}. On December they were {pct(test.summary.december_elo.avg_gap)} and{' '}
            {pct(test.summary.december_fit.avg_gap)}.
          </li>
          <li>
            <strong>Largest single gap:</strong> Model A {pct(test.summary.january_elo.largest_gap)}, Model B{' '}
            {pct(test.summary.january_fit.largest_gap)} (Model B's was {pct(test.summary.december_fit.largest_gap)} on
            December).
          </li>
          <li>
            <strong>Score per game (log10, higher is better):</strong> Model A{' '}
            {test.summary.january_elo.score.toFixed(4)}, Model B {test.summary.january_fit.score.toFixed(4)}.
          </li>
        </ul>
        <p>
          Model B's average gap was about {(test.summary.january_elo.avg_gap / test.summary.january_fit.avg_gap).toFixed(0)}{' '}
          times smaller than the Elo formula's, on games it had never seen. So the fit held up from one month to the
          next.
        </p>
        <p style={{marginBottom: 0}}>
          My predictions before opening it: Model B scores better than Model A (90% sure, true); its average gap is
          under 1 point (95% sure, true); its average gap is bigger than on December (97% sure, true, but only by{' '}
          {(100 * (test.summary.january_fit.avg_gap - test.summary.december_fit.avg_gap)).toFixed(2)} points, which is
          probably just noise).
        </p>
      </section>

      <h2 style={{fontSize: 22}}>What didn't work, and limits</h2>
      <ul>
        <li>Even after fitting, the most extreme bins are still a little overconfident.</li>
        <li>
          Model B's largest single gap grew on January. I did not investigate why, and I did not refit the model to
          fix it. The test covers one later month of blitz games only, not other time controls or years.
        </li>
        <li>I used the first {meta.games.toLocaleString()} blitz games in the file, not a random sample of the month.</li>
        <li>Draws count as half a point, and new accounts with unreliable ratings were not removed.</li>
        <li>
          Lichess uses the Glicko-2 rating system, not plain Elo. Why the gaps appear is an untested idea.
        </li>
      </ul>

      <p style={{fontSize: 16}}>
        Data: Lichess open database, standard rated games from December 2016 (training) and January 2017 (test),{' '}
        <a href="https://database.lichess.org/">database.lichess.org</a>.
      </p>
      <p style={{fontSize: 16}}>
        AI use: I used Claude to help the data scripts. I wrote the guess
        and made the choices about the question, the time control and the locked test set.
      </p>
    </main>
  );
}