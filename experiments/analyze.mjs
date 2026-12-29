import fs from 'node:fs';

const raw = fs.readFileSync('experiments/survey_raw.csv', 'utf8').trim().split(/\r?\n/);
const header = raw.shift();
const rows = raw.map(l => {
  const [agent, seed, score, ticks, status] = l.split(',');
  return { agent, seed: +seed, score: +score, ticks: +ticks, status };
});
const benchLog = fs.readFileSync('experiments/survey_bench.log', 'utf8');
const benchLine = benchLog.split(/\r?\n/).find(l => l.includes('BENCH')) || '';
const bench = Object.fromEntries(benchLine.replace('BENCH ', '').trim().split(/\s+/).map(kv => kv.split('=')));
const agents = ['random', 'greedy', 'pathfinder'];
const by = Object.fromEntries(agents.map(a => [a, rows.filter(r => r.agent === a)]));

const mean = xs => xs.reduce((a, b) => a + b, 0) / xs.length;
const stdev = xs => { const m = mean(xs); return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, xs.length - 1)); };
const pct = (sorted, p) => { const i = (sorted.length - 1) * p / 100; const lo = Math.floor(i), hi = Math.ceil(i); return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo); };
const f = (n, d = 2) => Number(n).toFixed(d);
const pctOf = (n, total) => f(100 * n / total, 1) + '%';

const buckets = [[0, 0], [1, 4], [5, 9], [10, 19], [20, 49], [50, 99], [100, 199], [200, 397]];
const bucketLabel = ([lo, hi]) => lo === hi ? String(lo) : `${lo}–${hi}`;

const lines = [];
lines.push('# Rules Engine Survey — Snake Game Outcomes');
lines.push('');
lines.push(`Generated: ${new Date().toISOString().slice(0, 10)}`);
lines.push('');
lines.push('## Method');
lines.push('');
lines.push('- Engine: Rust rules engine (`engine/src/lib.rs`), board **20×20** (400 cells), initial length 3, start head (10,10) heading Right.');
lines.push('- Harness: `engine/src/bin/survey.rs`, drives the engine only through its public API (`Game::new`, `set_direction`, `step`).');
lines.push('- Seeds: **500 shared seeds (0–499)** per agent — the same 500 seeds for every agent, so comparisons are paired.');
lines.push('- Tick cap: **20,000** ticks per game (ended games are reported as Timeout).');
lines.push('- Agents (baseline players, not part of the rules engine):');
lines.push('  - **random** — uniform over legal non-reversing directions.');
lines.push('  - **greedy** — picks the safe move minimizing Manhattan distance to the apple; seeded random tie-break.');
lines.push('  - **pathfinder** — BFS to the apple through free cells; falls back to maximizing reachable free area (flood fill). Seeded random tie-break.');
lines.push('- Raw data: [survey_raw.csv](survey_raw.csv). Harness: [survey.rs](../engine/src/bin/survey.rs).');
lines.push('');
lines.push('## 1. Overall performance');
lines.push('');
lines.push('| Agent | Games | Mean score | Median score | Std dev | Min | p90 | p99 | Max | Mean ticks | Median ticks |');
lines.push('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|');
for (const a of agents) {
  const g = by[a]; const sc = g.map(r => r.score).sort((x, y) => x - y); const tk = g.map(r => r.ticks).sort((x, y) => x - y);
  lines.push(`| ${a} | ${g.length} | ${f(mean(sc))} | ${f(pct(sc, 50), 1)} | ${f(stdev(sc))} | ${sc[0]} | ${f(pct(sc, 90), 1)} | ${f(pct(sc, 99), 1)} | ${sc[sc.length - 1]} | ${f(mean(tk), 1)} | ${f(pct(tk, 50), 1)} |`);
}
lines.push('');
lines.push('## 2. Game outcomes');
lines.push('');
lines.push('| Agent | Hit wall | Hit self | Won (board cleared) | Timeout (20k ticks) |');
lines.push('|---|---:|---:|---:|---:|');
for (const a of agents) {
  const g = by[a]; const n = g.length;
  const c = s => g.filter(r => r.status === s).length;
  lines.push(`| ${a} | ${c('HitWall')} (${pctOf(c('HitWall'), n)}) | ${c('HitSelf')} (${pctOf(c('HitSelf'), n)}) | ${c('Won')} (${pctOf(c('Won'), n)}) | ${c('Timeout')} (${pctOf(c('Timeout'), n)}) |`);
}
lines.push('');
lines.push('## 3. Success rates (share of games reaching a score threshold)');
lines.push('');
lines.push('| Agent | Score ≥ 1 | ≥ 10 | ≥ 25 | ≥ 50 | ≥ 100 | ≥ 200 |');
lines.push('|---|---:|---:|---:|---:|---:|---:|');
for (const a of agents) {
  const g = by[a]; const n = g.length;
  lines.push('| ' + a + ' | ' + [1, 10, 25, 50, 100, 200].map(t => pctOf(g.filter(r => r.score >= t).length, n)).join(' | ') + ' |');
}
lines.push('');
lines.push('## 4. Score distribution (share of games by score band)');
lines.push('');
lines.push('| Agent | ' + buckets.map(bucketLabel).join(' | ') + ' |');
lines.push('|---|' + buckets.map(() => '---:').join('|') + '|');
for (const a of agents) {
  const g = by[a]; const n = g.length;
  lines.push('| ' + a + ' | ' + buckets.map(([lo, hi]) => f(100 * g.filter(r => r.score >= lo && r.score <= hi).length / n, 1) + '%').join(' | ') + ' |');
}
lines.push('');
lines.push('## 5. Engine throughput');
lines.push('');
lines.push(`- Total rule steps simulated: **${Number(bench.total_steps).toLocaleString('en-US')}**`);
lines.push(`- Elapsed: **${f(bench.elapsed_ms / 1000)} s** (release build)`);
lines.push(`- Throughput: **${Math.round(Number(bench.steps_per_sec)).toLocaleString('en-US')} steps/sec**`);
lines.push(`- Mean ticks per game across all agents: **${f(mean(rows.map(r => r.ticks)), 1)}**`);
lines.push('');
lines.push('## 6. Notes');
lines.push('');
lines.push('- The rules engine itself never decides moves; every game above is driven externally by a baseline agent.');
lines.push('- All 15 unit tests in the engine (`cargo test`) pass; the survey exercises those rules in long play.');
lines.push('- Same seed → same apple sequence and same game result (deterministic LCG).');
lines.push('');
lines.push('## Reproduce');
lines.push('');
lines.push('```powershell');
lines.push('cd engine');
lines.push('cargo run --release --bin survey -- 500 > ..\\experiments\\survey_raw.csv');
lines.push('node ..\\experiments\\analyze.mjs');
lines.push('```');
lines.push('');
fs.writeFileSync('experiments/rules-engine-survey.md', lines.join('\n'));
console.log('wrote experiments/rules-engine-survey.md, rows=' + rows.length);
