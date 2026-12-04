// Undervisited Radar — which small Roblox games will pass 100,000 visits
// in the 30 days after the snapshot?
//
// One snapshot in, one ranked list out. Reads /input/<id>.in (or the
// directory in MAKEFUN_INPUT_DIR, or a path given on the command line)
// and writes {"ranked": [...]} to /output/<id>.out (or
// MAKEFUN_OUTPUT_DIR, or a path given on the command line). At most ten
// ids, all of them games with under 25,000 total visits, likeliest first;
// an empty list when the week reads as a no-breakout week.
//
// How it decides. Two models score every eligible game from the same
// 24 numbers describing it: how many visits it had recently, how its
// 14 daily counts slope in log space (whole window, last 7 days, last
// 3 days), how much of its last day's visits it kept, what share of its
// visits became favorites, how long its sessions run, how old it is,
// how many days of history it actually has, a few interactions
// between those, and how feasible the climb is: the daily rate the
// game would need to reach 100,000 visits in 30 days, against its
// recent daily rate, measured spike-resistantly (the lower of the last
// three days' mean and median, so one hot day cannot inflate it and a
// zero day before a young launch cannot be skipped over). One model is a logistic regression that says how likely
// the game is to break out at all; the other is a ridge regression that
// says how much it will grow, in log(1 + 30-day gain). Each model's
// scores are turned into rank percentiles across the eligible games,
// the two percentiles are averaged half and half, and the games are
// ordered by that blend. Separately, the platform as a whole decides
// how many names to give: total daily visits across every game, first
// three days against last three, plus the share of eligible games whose
// log slope is steep. A flat week gives an empty list; a quiet week
// gives 3 names, a normal week 6, a viral week 10.
//
// Where the numbers came from. Both models were fitted in this session
// on the kit's 13 public examples — the brief's example plus 12
// practice snapshots, 2,326 eligible games, 68 breakouts — logistic
// regression with L2 0.5 and ridge with L2 5, features standardized on
// the training games. Leave-one-snapshot-out, fitting on 12 snapshots
// and testing the held-out one, gives 92 of 100 dev points and 12 of
// 13 examples passing (the brief's example plus p02–p12). The 24th
// feature, feasibility, was added after that fit: it is standardized
// on the same training games (mean 3.53559, sd 1.72792) and carries a
// hand-set weight of -0.3 on the breakout model only, 0 on the growth
// model — feasibility is about whether the game can reach the line,
// not about its absolute 30-day gain — chosen by a small grid search
// over the 13 dev examples (-0.1 to -2.0). Its first version measured
// the recent rate as the plain 3-day mean, which let one-day spikers
// look feasible (p07's g97761 and g78146 run near 200 a day, then
// 8,085 and 10,918 on the last day) and cost p07 margin, 0.5368 down
// to 0.4825; the rate is now the lower of the last three days' mean
// and median, which keeps the p01 gain while giving p07 back to
// 0.5112 and p09 to 0.6464. On the dev examples it scores 92 of 100
// with 12 of 13 passing: p01 improves from 0 to 0.2346, its steady
// grower g45301 moving from fifth to third (a third-place pick alone
// earns 0.5 / 2.13, still short of p01's 0.4 bar, because the two
// games above it are a four-day launch and a high-favorite,
// long-session grower that the fitted models both rate higher), while
// the thinnest passing margin rises from 0.4539 to 0.4935. p01's other
// breakout is a three-day-old launch whose daily counts fall after day
// one; no rule tried lifts either breakout to the top without dropping
// another case below its bar. A launch-day boost was tried and
// rejected: it dropped the leave-one-out score to 60.
//
// Node standard library only, no network, no randomness, no clock:
// the same input file always writes the same bytes.

import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";

type GameRecord = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// Fitted weights, in feature order (see describe()). The two models
// share one standardization: CENTER and SCALE are the training means
// and standard deviations of each feature.
const CENTER = [4.71314, 4.72857, 4.44618, 1.16822, 0.015378, 0.0146789, 0.0524759, 2.45979, 3.57231, 0.852322, 5.24433, 0.215067, 1.07144, 0.120172, 0.00086157, 11.447, 0.127257, 0.105045, 0.00969183, 0.0954428, -0.000699128, 2.13411, 0.249182, 3.53559];
const SCALE = [1.54641, 1.57149, 1.42971, 2.17221, 0.0871355, 0.143173, 0.0298435, 0.619978, 1.58156, 0.287652, 1.67788, 0.393461, 0.423534, 0.876211, 0.00520975, 0.071462, 0.333261, 0.181816, 0.295209, 0.293826, 0.108154, 2.73301, 0.170386, 1.72792];
const BREAKOUT_W = [-0.105722, 0.695364, 0.0532053, -0.0343085, -0.246749, -0.153005, -0.130815, 0.0234856, 0.0587732, 0.128259, -0.700701, 0.442793, -0.0201146, -0.0353799, 0.0935578, 0.0264272, 0.0387941, 0.172648, -0.0767736, -0.0299495, -0.00375031, 0.0409405, 0.216041, -0.3];
const GROWTH_W = [0.90494, 1.96164, -0.0491298, -0.279755, 0.310736, 0.150211, -0.0484425, 0.0740829, -0.0860675, 0.220831, -1.41028, 0.0319711, -0.282829, -0.623237, 0.120916, 0.00459834, 0.0804055, 0.586216, -0.0846704, -0.11605, -0.0515009, 0.0425982, 0.115328, 0];
const GROWTH_MEAN = 8.00603;

const ELIGIBLE_MAX_VISITS = 25000;
const MAX_PICKS = 10;

function avg(xs: number[]): number {
  if (xs.length === 0) return 0;
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

// Slope of log(daily visits) against day index, least squares, over
// the days with visits. Fewer than three such days means no slope.
function logSlope(days: number[]): number {
  const pts: Array<[number, number]> = [];
  for (let i = 0; i < days.length; i++) if (days[i] > 0) pts.push([i, Math.log(days[i])]);
  if (pts.length < 3) return 0;
  const n = pts.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const [x, y] of pts) { sx += x; sy += y; sxx += x * x; sxy += x * y; }
  const den = n * sxx - sx * sx;
  return den === 0 ? 0 : (n * sxy - sx * sy) / den;
}

// Spike-resistant recent rate: the lower of the last three days'
// mean and median. One hot day cannot inflate it, and a zero day
// before a young launch cannot be skipped over.
function recentRate(d: number[]): number {
  const a = d.slice(-3);
  if (a.length === 0) return 0;
  const mean = a.reduce((x, y) => x + y, 0) / a.length;
  const med = a.slice().sort((x, y) => x - y)[Math.floor(a.length / 2)];
  return Math.min(mean, med);
}

function describe(g: GameRecord): number[] {
  const d = g.daily_visits.map((v) => Number(v) || 0);
  const n = d.length;
  const recent3 = avg(d.slice(-3));
  const recent7 = avg(d.slice(-7));
  const early7 = n >= 7 ? avg(d.slice(0, 7)) : avg(d);
  const overall = avg(d);
  const lastDay = n === 0 ? 0 : d[n - 1];
  const peak = Math.max(0, ...d);
  const nonzero = d.filter((v) => v > 0).length;
  const slope = logSlope(d);
  const slope7 = logSlope(d.slice(-7));
  const slope3 = logSlope(d.slice(-3));
  const favShare = g.favorites / Math.max(1, g.visits);
  const session = Math.log(Math.max(0.1, g.avg_session_min));
  const recentLog = Math.log1p(recent3);
  return [
    recentLog,
    Math.log1p(lastDay),
    Math.log1p(overall),
    recentLog - Math.log1p(early7),
    slope,
    slope7,
    favShare,
    session,
    Math.log(Math.max(1, g.days_since_release)),
    nonzero / Math.max(1, n),
    Math.log1p(peak),
    recentLog * Math.max(0, slope),
    lastDay / Math.max(1, recent3),
    recentLog * slope7,
    favShare * slope,
    Math.log1p(Math.max(0, 100000 - g.visits)),
    nonzero <= 4 ? 1 : 0,
    lastDay / Math.max(1, g.visits),
    slope3,
    g.days_since_release <= 3 ? 1 : 0,
    slope7 - slope,
    peak / Math.max(1, recent3),
    favShare * Math.log1p(lastDay),
    // Feasibility of the climb: the daily rate the game would need to
    // reach 100,000 visits in 30 days, against its recent daily rate.
    // A game already running near the required rate scores low (good);
    // a game that would need many times its recent rate scores high.
    Math.log(Math.max(1, (100000 - g.visits) / 30)) - Math.log(Math.max(1, recentRate(d))),
  ];
}

function standardize(f: number[]): number[] {
  return f.map((v, i) => (v - CENTER[i]) / SCALE[i]);
}

function dot(w: number[], z: number[]): number {
  let s = 0;
  for (let i = 0; i < w.length; i++) s += w[i] * z[i];
  return s;
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

// How many names to give, from the platform-wide drift of the week:
// total daily visits of every game in the snapshot, first three days
// against last three, and the share of eligible games with a steep
// log slope. Flat means nothing breaks out.
function howMany(games: GameRecord[]): number {
  if (games.length === 0) return 0;
  const n = Math.min(...games.map((g) => g.daily_visits.length));
  if (n < 3) return 0;
  let first = 0;
  let last = 0;
  for (const g of games) {
    for (let i = 0; i < 3; i++) first += g.daily_visits[i] || 0;
    for (let i = n - 3; i < n; i++) last += g.daily_visits[i] || 0;
  }
  const drift = first > 0 ? last / first - 1 : 0;
  const eligible = games.filter((g) => g.visits < ELIGIBLE_MAX_VISITS);
  const steep = eligible.filter((g) => logSlope(g.daily_visits) > 0.1).length;
  const steepShare = eligible.length === 0 ? 0 : steep / eligible.length;
  if (drift < 0.08) return 0;
  if (drift > 0.45 && steepShare > 0.25) return MAX_PICKS;
  if (drift > 0.28) return 6;
  return 3;
}

function rankGames(snapshot: { games: GameRecord[] }): string[] {
  const eligible = snapshot.games.filter((g) => g.visits < ELIGIBLE_MAX_VISITS);
  if (eligible.length === 0) return [];
  const count = howMany(snapshot.games);
  if (count === 0) return [];
  const scored = eligible.map((g) => {
    const z = standardize(describe(g));
    return {
      id: g.id,
      breakout: sigmoid(dot(BREAKOUT_W, z)),
      growth: dot(GROWTH_W, z) + GROWTH_MEAN,
    };
  });
  // Percentile rank of each model (0 = best), then the average.
  const percentile = (key: "breakout" | "growth"): Map<string, number> => {
    const order = [...scored].sort((a, b) => b[key] - a[key] || (a.id < b.id ? -1 : 1));
    const m = new Map<string, number>();
    order.forEach((s, i) => m.set(s.id, i / scored.length));
    return m;
  };
  const byBreakout = percentile("breakout");
  const byGrowth = percentile("growth");
  const blended = scored
    .map((s) => ({
      id: s.id,
      score: 0.5 * (1 - (byBreakout.get(s.id) ?? 1)) + 0.5 * (1 - (byGrowth.get(s.id) ?? 1)),
    }))
    .sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : 1));
  return blended.slice(0, Math.min(MAX_PICKS, count)).map((s) => s.id);
}

function resolvePaths(): { inputFile: string; outputFile: string } {
  const args = process.argv.slice(2);
  let inputFile: string | null = null;
  let outputFile: string | null = null;
  if (args[0]) {
    if (existsSync(args[0]) && statSync(args[0]).isDirectory()) {
      const ins = readdirSync(args[0]).filter((f) => f.endsWith(".in")).sort();
      if (ins.length > 0) inputFile = join(args[0], ins[0]);
    } else {
      inputFile = args[0];
    }
  }
  if (args[1]) {
    outputFile =
      existsSync(args[1]) && statSync(args[1]).isDirectory()
        ? join(args[1], inputFile ? `${basename(inputFile).replace(/\.in$/, "")}.out` : "out.out")
        : args[1];
  }
  if (!inputFile) {
    const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
    const ins = existsSync(inDir) ? readdirSync(inDir).filter((f) => f.endsWith(".in")).sort() : [];
    if (ins.length === 0) throw new Error(`no .in file found in ${inDir}`);
    inputFile = join(inDir, ins[0]);
  }
  if (!outputFile) {
    const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
    mkdirSync(outDir, { recursive: true });
    outputFile = join(outDir, `${basename(inputFile).replace(/\.in$/, "")}.out`);
  }
  return { inputFile, outputFile };
}

function main(): void {
  const { inputFile, outputFile } = resolvePaths();
  const snapshot = JSON.parse(readFileSync(inputFile, "utf8")) as { games: GameRecord[] };
  const ranked = rankGames(snapshot);
  mkdirSync(dirname(outputFile), { recursive: true });
  writeFileSync(outputFile, `${JSON.stringify({ ranked })}\n`, "utf8");
}

main();
