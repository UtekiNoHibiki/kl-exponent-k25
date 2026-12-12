// rounds.js file Na N1 N3 log.jsonl numWindows workers [chunkMB] [only=3,7] [q=8]: Neon's judge in parts. Each round starts `workers` processes on the next windows not yet in the log, so that they
// read the same stretch of the file together (the system's file cache serves all from one read). A window's line is written only when the window is done: start it again and it goes on.
// rounds.js sum log.jsonl k Na N1 N3: the verdict, from the log alone. PROVEN only if the windows cover 0 ... Q-1 with no gap, every line has the same settings and 0 failing.
'use strict';
const fs = require('fs'), cp = require('child_process'), a = process.argv.slice(2), big = (_, v) => typeof v === 'bigint' ? v.toString() : v;
function lines(f) { if (!fs.existsSync(f)) return []; return fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map(x => { try { return JSON.parse(x); } catch (e) { return null; } }).filter(x => x && x.win !== undefined); }
if (a[0] === 'sum') {
  const L = lines(a[1]), k = Number(a[2]), by = new Map(), bad = []; let n = 3n ** BigInt(k - 1), sum = 0n, fail = 0n, bf = 0n, min = null, spot = 0, at = 0;
  for (const x of L) { const s = JSON.stringify([x.fail, x.badFloat, x.minS8, x.minI, x.from, x.to]); if (by.has(x.win) && by.get(x.win).s !== s) bad.push('window ' + x.win + ' twice, differently'); by.set(x.win, { x, s }); }
  const W = [...by.values()].map(v => v.x).sort((p, q) => p.from - q.from), key = x => [x.k, x.q, x.Q, x.numWindows, x.W_warm, x.Ka, x.Na, x.N1, x.N3, x.size, x.bits].join();
  for (const x of W) { if (key(x) !== key(W[0])) bad.push('settings differ at window ' + x.win); if (x.from !== at) bad.push('gap or overlap at ' + at + ', window ' + x.win); at = x.to; sum += BigInt(x.checked); fail += BigInt(x.fail); bf += BigInt(x.badFloat);
    if (x.spotS8 !== x.minS8) spot++; if (min === null || BigInt(x.minS8) < BigInt(min.minS8)) min = x; }
  if (!W.length) bad.push('empty log'); else { const z = W[0]; if (z.k !== k || z.Na !== a[3] || z.N1 !== a[4] || z.N3 !== a[5]) bad.push('not the k or the coefficients asked for'); if (at !== z.Q) bad.push('ends at ' + at + ' of ' + z.Q); if (z.bits !== 12 && (z.bits !== 32 || z.size !== 48 + 8 * 3 ** (k - 3))) bad.push('file size'); }
  if (sum !== n) bad.push('classes ' + sum + ' of ' + n);
  console.log(JSON.stringify({ verdict: bad.length ? 'INCOMPLETE' : fail === 0n && bf === 0n ? 'PROVEN' : 'REFUSED', k, windows: W.length, classes: sum, want: n, failing: fail, badFloat: bf, leastS8: min && min.minS8, atClass: min && min.minI, spotDiffer: spot, problems: bad.slice(0, 8) }, big)); process.exit(bad.length || fail || bf ? 1 : 0);
} else if (a[0] === 'one') {
  const [, f, Na, N1, N3, log, nw, win, ch, q] = a, { judgeFile } = require('./judge12.js'), o = { windows: [Number(win)], numWindows: Number(nw), chunkBytes: Number(ch) * 1048576, onWindow: r => { const d = fs.openSync(log, 'a'); fs.writeSync(d, JSON.stringify(r, big) + '\n'); fs.fsyncSync(d); fs.closeSync(d); } };
  if (q) o.q = Number(q); judgeFile(f, { Na: BigInt(Na), N1: BigInt(N1), N3: BigInt(N3) }, o);
} else (async () => {
  const p = a.filter(x => !/=/.test(x)), g = {}; a.forEach(x => { const m = /^(only|q)=(.*)$/.exec(x); if (m) g[m[1]] = m[2]; }); const [f, Na, N1, N3, log, nw, P, ch] = p;
  const hb = Buffer.alloc(16), hf = fs.openSync(f); fs.readSync(hf, hb, 0, 16, 0); fs.closeSync(hf); const Q = 3 ** (g.q ? Number(g.q) : require('./judge12.js').chooseDefaultQ(Number(hb.readBigUInt64LE(8)))), U = Math.ceil(Q / Number(nw));  // a window that starts at or past Q is empty
  for (let tries = 0; tries < 3;) { const done = new Set(lines(log).map(x => x.win)), all = g.only ? g.only.split(',').map(Number) : Array.from({ length: Number(nw) }, (_, i) => i), todo = all.filter(w => !done.has(w) && w * U < Q); if (!todo.length) { console.log('all windows done'); return; }
    const now = todo.slice(0, Number(P)), t = Date.now(), r = await Promise.all(now.map(w => new Promise(ok => cp.spawn(process.execPath, [__filename, 'one', f, Na, N1, N3, log, nw, String(w), ch || '6'].concat(g.q ? [g.q] : []), { stdio: 'inherit' }).on('close', ok))));
    const s = (Date.now() - t) / 1000, left = todo.length - now.length; console.log(new Date().toISOString().slice(11, 19), 'windows', now.join(), 'exit', r.join(), s.toFixed(0) + ' s, left', left, 'about', (left / now.length * s / 3600).toFixed(2), 'h'); if (process.env.COPYTO) try { fs.copyFileSync(log, process.env.COPYTO); } catch (e) { console.log('the copy of the log failed: ' + e.message); } const now2 = new Set(lines(log).map(x => x.win)); tries = r.some(x => x) || now.some(w => !now2.has(w)) ? tries + 1 : 0; }
  console.log('STOPPED: three rounds with an error'); process.exit(1);
})();
