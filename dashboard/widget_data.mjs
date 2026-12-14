// Builds the phone widget's data.json from the tracker's documents: the model account since its start
// (strategy vs the S&P 500 and Nasdaq-100 funds), the spin-offs it holds, and the next dated buy or sell.
// Usage: node widget_data.mjs <docs dir with market/*.json, prices/*.json, checks/*.json> <out data.json>
import fs from 'fs'; import vm from 'vm'; import path from 'path';
const [docs, out] = process.argv.slice(2);
const html = fs.readFileSync(new URL('./spinoff_tracker.html', import.meta.url), 'utf8');
const ctx = vm.createContext({}); vm.runInContext(html.match(/<script id="spin-logic">([\s\S]*?)<\/script>/)[1], ctx);
const L = ctx.SpinLogic;
const rd = p => JSON.parse(fs.readFileSync(p, 'utf8'));
const dir = d => (fs.existsSync(path.join(docs, d)) ? fs.readdirSync(path.join(docs, d)).filter(f => f.endsWith('.json')) : []);
const prices = {}; for (const f of dir('prices')) { const s = L.normSeries(rd(path.join(docs, 'prices', f))); if (s) prices[f.slice(0, -5)] = s; }
const checks = {}; for (const f of dir('checks')) checks[f.slice(0, -5)] = rd(path.join(docs, 'checks', f));
const pipe = rd(path.join(docs, 'market/pipeline.json')).items, days = rd(path.join(docs, 'market/calendar.json')).days;
const today = new Intl.DateTimeFormat('en-CA', { timeZone: 'America/New_York' }).format(new Date());
const m = L.modelPortfolio(pipe, checks, prices, days, 8, today);
if (!m || !m.now) throw new Error('no model yet');
const r3 = x => (x == null ? null : Math.round(x * 10000) / 10000);
const step = Math.max(1, Math.ceil(m.dates.length / 60)), series = [];
for (let i = 0; i < m.dates.length; i += step) series.push({ d: m.dates[i], s: r3(m.model[i]), p: r3(m.sp[i]), q: r3(m.nq[i]) });
const n = m.dates.length - 1; if (series[series.length - 1].d !== m.dates[n]) series.push({ d: m.dates[n], s: r3(m.model[n]), p: r3(m.sp[n]), q: r3(m.nq[n]) });
const held = m.trades.filter(t => !t.sold).map(t => ({ t: t.ticker, r: r3(t.ret), sell: t.sell || '' })).slice(0, 8);
const nexts = [];
for (const it of pipe) if (it.ticker && it.status === 'watch' && it.buy_date >= today && !(checks[it.id] && checks[it.id].genuine === false)) nexts.push({ kind: 'buy', t: L.cleanTicker(it.ticker), date: it.buy_date });
for (const h of held) if (h.sell) nexts.push({ kind: 'sell', t: h.t, date: h.sell });
nexts.sort((a, b) => (a.date < b.date ? -1 : 1));
const data = { at: new Date().toISOString().replace(/\.\d+Z$/, 'Z'), since: m.start, asof: m.end, strat: r3(m.now.model), sp: r3(m.now.sp), nq: r3(m.now.nq), bought: m.bought, held, next: nexts[0] || null, series };
fs.writeFileSync(out, JSON.stringify(data));
console.log('wrote', out, JSON.stringify(data).length, 'bytes');
