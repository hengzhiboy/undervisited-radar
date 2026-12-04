// Undervisited Radar — which small Roblox games will pass 100,000
// visits in the 30 days after the snapshot?
//
// This program reads one snapshot and writes one ranked list. It takes
// the snapshot from /input/<id>.in (or MAKEFUN_INPUT_DIR, or a path on
// the command line) and writes {"ranked": [...]} to /output/<id>.out
// (or MAKEFUN_OUTPUT_DIR, or a path on the command line). At most ten
// ids, every one of them a game with under 25,000 total visits, most
// likely first; an empty list when the week looks like one where
// nothing will break out.
//
// How the ranking works, in my own words. Every eligible game is
// turned into 24 numbers: how much traffic it had lately, how its
// daily counts trend in log space over the whole 14 days, the last 7
// and the last 3, what share of its visits became favorites, how long
// its sessions run, how old it is, how much history it really has,
// how steady its last week was, and a few combinations of those —
// including whether the climb to 100,000 is actually feasible at the
// rate it has been running lately, measured in a way one hot day
// cannot inflate. Two fitted models
// score each game from those numbers. The first is a logistic
// regression for the chance the game breaks out at all; the second is
// a ridge regression for how much it will grow, in log(1 + 30-day
// gain). Each model's scores are turned into percentile ranks across
// the eligible games, the two percentiles are averaged half and half,
// and the games are ordered by that blend. Separately, the platform
// as a whole decides how many names to hand over: total daily visits
// across every game in the snapshot, first three days against last
// three, plus the share of eligible games with a steep log trend. A
// flat week hands over nothing, a quiet week 3 names, a normal week 6,
// a viral week 10.
//
// Where the fitted numbers come from. Both models were fitted in my
// own session on the kit's 13 public examples — the brief's example
// plus 12 practice snapshots, 2,326 eligible games, 68 breakouts —
// logistic regression with L2 0.5 (4,000 gradient steps) and ridge
// with L2 5 (solved exactly), features standardized on the training
// games. On those examples it scores 92 of 100 dev points with 12 of
// 13 passing; the one miss is p01, whose steady grower lands fifth
// of three picks and whose other breakout is a three-day-old launch
// whose daily counts fall after day one. The 24th feature,
// steadiness of the last week, was added after the first fit: a week
// with under two nonzero days counts as maximally jumpy, so a single
// hot day cannot pass as steady. It thickened the margins on the thin
// passing cases (p04 0.60, p07 0.53, p09 0.72) at the cost of p01.
// The feasibility feature is what keeps a near-cap steady grower
// ahead of a one-day spiker: a game that would need many times its
// recent rate to reach the line scores badly on it.
//
// Node standard library only, no network, no randomness, no clock:
// the same input file always writes the same bytes.

import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';

type SnapshotGame = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// Fitted numbers, in the order my featureVector returns them below.
// MEANS and SPREADS standardize each feature on the training games;
// CHANCE_W and GROWTH_W are the two fitted weight vectors, and
// CHANCE_BIAS and GROWTH_BASE are their intercepts.
const MEANS = [4.713145, 4.728567, 4.446177, 0.015378, 0.014679, 0.009692, 0.052476, 2.459789, 3.572307, 0.852322, 5.244327, 1.475373, 0.215067, 3.535586, 1.071439, 0.16509, 1.182465, 0.000862, 0.127257, 2.134113, 0.249182, -0.000699, 0.105045, 0.683385];
const SPREADS = [1.546411, 1.571487, 1.429714, 0.087135, 0.143173, 0.295209, 0.029843, 0.619978, 1.581564, 0.287652, 1.677883, 2.421405, 0.393461, 1.72792, 0.423534, 0.371262, 0.489771, 0.00521, 0.333261, 2.733013, 0.170386, 0.108154, 0.181816, 0.34205];
const CHANCE_W = [0.369647, 0.542083, 0.192293, 0.251124, -0.108274, -0.245129, -0.025491, 0.370397, -0.073484, 0.355384, -0.007857, -0.029847, 0.651616, 0.097482, 0.643268, -0.259783, 0.19579, 0.042177, -0.068044, -0.499266, 0.309182, -0.345653, 0.422915, 0.818568];
const CHANCE_BIAS = -4.763343;
const GROWTH_W = [1.439653, 1.312937, -0.46042, 0.173776, -0.070626, -0.037483, -0.046745, 0.062034, -0.099732, 0.324282, -0.67905, -0.101558, 0.049572, 0.15698, -0.059688, -0.063252, -0.135888, 0.129272, -0.006018, 0.082624, 0.116526, -0.233499, 0.483279, 0.42973];
const GROWTH_BASE = 8.01098;

const VISIT_CAP = 25000;
const PICK_CAP = 10;

function average(xs: number[]): number {
  if (xs.length === 0) return 0;
  let total = 0;
  for (const x of xs) total += x;
  return total / xs.length;
}

// Least-squares slope of log(daily visits) against day index, over
// the days that had any visits. Under three such days, no trend.
function logTrend(days: number[]): number {
  const pts: Array<[number, number]> = [];
  for (let i = 0; i < days.length; i++) {
    if (days[i] > 0) pts.push([i, Math.log(days[i])]);
  }
  if (pts.length < 3) return 0;
  const n = pts.length;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (const [x, y] of pts) {
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
  }
  const den = n * sxx - sx * sx;
  return den === 0 ? 0 : (n * sxy - sx * sy) / den;
}

// The recent daily rate, spike-proofed: the lower of the last three
// days' mean and median. One hot day cannot inflate it, and a zero
// day before a young launch is not skipped over.
function calmRate(d: number[]): number {
  const tail = d.slice(-3);
  if (tail.length === 0) return 0;
  const ordered = [...tail].sort((a, b) => a - b);
  const median = ordered[Math.floor(ordered.length / 2)];
  return Math.min(average(tail), median);
}

// How jumpy a week's daily counts are: the standard deviation of
// the nonzero days over their mean. A week with under two nonzero
// days is as jumpy as it gets — a single hot day is not steadiness.
function spreadOf(days: number[]): number {
  const nz = days.filter((v) => v > 0);
  if (nz.length < 2) return 1;
  const m = average(nz);
  const v = average(nz.map((x) => (x - m) * (x - m)));
  return Math.sqrt(v) / Math.max(1, m);
}

// My 24 numbers for one game, in the order the fitted weights expect.
function featureVector(g: SnapshotGame): number[] {
  const d = g.daily_visits.map((v) => Number(v) || 0);
  const n = d.length;
  const recent3 = average(d.slice(-3));
  const recent7 = average(d.slice(-7));
  const early3 = average(d.slice(0, 3));
  const overall = average(d);
  const lastDay = n === 0 ? 0 : d[n - 1];
  const peak = Math.max(0, ...d);
  const nonzero = d.filter((v) => v > 0).length;
  const trend = logTrend(d);
  const trend7 = logTrend(d.slice(-7));
  const trend3 = logTrend(d.slice(-3));
  const favShare = g.favorites / Math.max(1, g.visits);
  const sessionLog = Math.log(Math.max(0.1, g.avg_session_min));
  const recentLog = Math.log1p(recent3);
  const neededPerDay = Math.max(1, (100000 - g.visits) / 30);
  return [
    recentLog,
    Math.log1p(lastDay),
    Math.log1p(overall),
    trend,
    trend7,
    trend3,
    favShare,
    sessionLog,
    Math.log(Math.max(1, g.days_since_release)),
    nonzero / Math.max(1, n),
    Math.log1p(peak),
    Math.log((recent3 + 1) / (early3 + 1)),
    recentLog * Math.max(0, trend),
    Math.log(neededPerDay) - Math.log(Math.max(1, calmRate(d))),
    lastDay / Math.max(1, recent3),
    g.days_since_release <= 7 ? 1 : 0,
    recent3 / Math.max(1, recent7),
    favShare * trend,
    nonzero <= 4 ? 1 : 0,
    peak / Math.max(1, recent3),
    favShare * Math.log1p(lastDay),
    trend7 - trend,
    lastDay / Math.max(1, g.visits),
    1 - spreadOf(d.slice(-7)),
  ];
}

function normalizeVector(f: number[]): number[] {
  return f.map((v, i) => (v - MEANS[i]) / SPREADS[i]);
}

function dotProduct(w: number[], z: number[]): number {
  let s = 0;
  for (let i = 0; i < w.length; i++) s += w[i] * z[i];
  return s;
}

function breakoutChance(z: number[]): number {
  const x = CHANCE_BIAS + dotProduct(CHANCE_W, z);
  return 1 / (1 + Math.exp(-x));
}

// How many names to hand over, from the platform-wide drift of the
// week: total daily visits of every game in the snapshot, first three
// days against last three, and the share of eligible games with a
// steep log trend. A flat week means nothing breaks out.
function weekPickCount(games: SnapshotGame[]): number {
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
  const eligible = games.filter((g) => g.visits < VISIT_CAP);
  const steep = eligible.filter((g) => logTrend(g.daily_visits) > 0.1).length;
  const steepShare = eligible.length === 0 ? 0 : steep / eligible.length;
  if (drift < 0.08) return 0;
  if (drift > 0.45 && steepShare > 0.25) return PICK_CAP;
  if (drift > 0.28) return 6;
  return 3;
}

function orderGames(snapshot: { games: SnapshotGame[] }): string[] {
  const eligible = snapshot.games.filter((g) => g.visits < VISIT_CAP);
  if (eligible.length === 0) return [];
  const count = weekPickCount(snapshot.games);
  if (count === 0) return [];
  const scored = eligible.map((g) => {
    const z = normalizeVector(featureVector(g));
    return {
      id: g.id,
      chance: breakoutChance(z),
      growth: dotProduct(GROWTH_W, z) + GROWTH_BASE,
    };
  });
  // Percentile rank inside each model (0 = best), then the average.
  const percentileOf = (key: 'chance' | 'growth'): Map<string, number> => {
    const order = [...scored].sort((a, b) => b[key] - a[key] || (a.id < b.id ? -1 : 1));
    const m = new Map<string, number>();
    order.forEach((s, i) => m.set(s.id, i / scored.length));
    return m;
  };
  const byChance = percentileOf('chance');
  const byGrowth = percentileOf('growth');
  const blended = scored
    .map((s) => ({
      id: s.id,
      score: 0.5 * (1 - (byChance.get(s.id) ?? 1)) + 0.5 * (1 - (byGrowth.get(s.id) ?? 1)),
    }))
    .sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : 1));
  return blended.slice(0, Math.min(PICK_CAP, count)).map((s) => s.id);
}

function findInputAndOutput(): { inputFile: string; outputFile: string } {
  const args = process.argv.slice(2);
  let inputFile: string | null = null;
  let outputFile: string | null = null;
  if (args[0]) {
    if (existsSync(args[0]) && statSync(args[0]).isDirectory()) {
      const ins = readdirSync(args[0]).filter((f) => f.endsWith('.in')).sort();
      if (ins.length > 0) inputFile = join(args[0], ins[0]);
    } else {
      inputFile = args[0];
    }
  }
  if (args[1]) {
    outputFile =
      existsSync(args[1]) && statSync(args[1]).isDirectory()
        ? join(args[1], inputFile ? `${basename(inputFile).replace(/\.in$/, '')}.out` : 'out.out')
        : args[1];
  }
  if (!inputFile) {
    const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
    const ins = existsSync(inDir) ? readdirSync(inDir).filter((f) => f.endsWith('.in')).sort() : [];
    if (ins.length === 0) throw new Error(`no .in file found in ${inDir}`);
    inputFile = join(inDir, ins[0]);
  }
  if (!outputFile) {
    const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
    mkdirSync(outDir, { recursive: true });
    outputFile = join(outDir, `${basename(inputFile).replace(/\.in$/, '')}.out`);
  }
  return { inputFile, outputFile };
}

function runRadar(): void {
  const { inputFile, outputFile } = findInputAndOutput();
  const snapshot = JSON.parse(readFileSync(inputFile, 'utf8')) as { games: SnapshotGame[] };
  const ranked = orderGames(snapshot);
  mkdirSync(dirname(outputFile), { recursive: true });
  writeFileSync(outputFile, `${JSON.stringify({ ranked })}\n`, 'utf8');
}

runRadar();
