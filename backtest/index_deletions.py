"""Phase 37: buy companies thrown out of the S&P 500 (forced selling by index funds, the spin-off logic again).

Rules were written down and committed before any return was computed (only the removals per year were counted).

Why: funds tracking the index must sell a removed stock whatever its price. Research Affiliates (2024, "Nixed")
report that such stocks beat the market by ~5% a year for five years over 1990-2022, but not over the last decade.
The firm sells a fund built on it, so this is an independent check, not a discovery.

Events: "Historical components of the S&P 500" (Wikipedia, page saved 2026-12-21), rows with a removed company and an
effective date from 2007-01-01 (earlier years list only a handful) to 2025-10-14 (so a 12-month hold can finish).
compustat_index_members.parquet cannot be used: WRDS gave us only the CURRENT members of the S&P indexes.
Matching: removed name (and ticker) to a Compustat company that traded on the effective date with a market cap of
at least $100M in the 30 days before; best name match, similarity >= 0.80, or same ticker and similarity >= 0.50.
Unmatched names are listed, never guessed.
Amended before any return was computed: the automatic match was reviewed by name and HAND corrects it (wrong or missing
companies, mostly since renamed). HAND = None drops lines that were no forced sale: a share class (Comcast K), or a
company that stayed in the index under another line (Kraft/Mondelez, Alcoa/Arconic, DuPont, Willis), or that was
absorbed by a merger. One event per company and date.
Entry: open 21 trading days after the effective date (same as the spin-off rule). Tradeable: last close >= $1 and
average daily dollar volume >= $100K over the prior 20 days. Companies removed because they were bought stop trading
and drop out here. Costs: Corwin-Schultz half-spread + 0.15% FX, each way. If a stock dies for a performance reason
during the hold: Shumway -30% (NYSE/AMEX) or -55% (others), as in every earlier phase.
MAIN: hold 252 trading days. Benchmark: SPY total return over exactly the same days.
Secondary (reported, cannot pass on its own): hold 5 years (1,260 days, events to 2021-10).
Periods: 2007-2015 and 2016-2025. No older holdout exists for this idea, which makes a pass weaker than spin-offs'.
Reported: n, mean and median excess per trade, share beating SPY, month-clustered t; book (equal amount per event,
bought and held, idle days in SPY): CAGR, Sharpe, max drawdown, average positions; also without the 5 best trades.
Pre-written bar: MAIN mean excess > 0 with t >= 2 over all years AND > 0 in both periods AND the book beats SPY on
CAGR in both periods AND holds >= 8 positions on average.
"""
import difflib
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .common import get_logger
from .compustat import NYSE_AMEX, PERFORMANCE_DELIST, SHUMWAY
from .filters import corwin_schultz

LOG = get_logger('index_deletions')
START, END, FX, DELAY = '2007-01-01', '2025-10-14', 0.0015, 21
STOP = set('inc corp co cos holdings holding group ltd the company companies corporation plc llc incorporated limited '
           'lp trust cl class a b new old com'.split())


HAND = {  # (ticker, year) -> gvkey, or None to drop
    ('ABK', 2008): '024287', ('FRE', 2008): '015208', ('FNM', 2008): '004601', ('CBE', 2009): '003497',
    ('CBE', 2012): '003497', ('TEL', 2009): '177267', ('COV', 2009): '177264', ('COV', 2015): '177264',
    ('ODP', 2010): '014624', ('RSH', 2011): '010332', ('WFR', 2011): '060992', ('SLE', 2012): '009411',
    ('DV', 2012): '003905', ('FII', 2013): '066731', ('SAI', 2013): '165123', ('JCP', 2013): '008446',
    ('JDSU', 2013): '029241', ('CLF', 2014): '003107', ('SLM', 2014): '020430', ('RDC', 2014): '009258',
    ('NBR', 2015): '001661', ('WIN', 2015): '174490', ('ATI', 2015): '010405', ('NE', 2015): '011925',
    ('CSC', 2015): '003336', ('CNX', 2016): '120093', ('ESV', 2016): '002270', ('OI', 2016): '008215',
    ('ENDP', 2017): '063645', ('FTR', 2017): '135484', ('YHOO', 2017): '062634', ('RIG', 2017): '028338',
    ('MNK', 2017): '018086', ('SIG', 2018): '015520', ('WYN', 2018): '174729', ('PCG', 2019): '008264',
    ('CPRI', 2020): '198058', ('ADS', 2020): '143974', ('AIV', 2020): '030490', ('FTI', 2021): '030923',
    ('HFC', 2021): '005667', ('PRGO', 2021): '024782', ('FBHS', 2022): '188255', ('SIVB', 2023): '017120',
    ('KFT', 2012): None, ('HNZ', 2013): None, ('CMCSK', 2015): None, ('GMCR', 2016): None, ('CCE', 2016): None,
    ('GAS', 2016): None, ('TYC', 2016): None, ('AA', 2016): None, ('DD', 2017): None, ('DOW', 2017): None,
    ('DWDP', 2019): None, ('ARNC', 2020): None, ('AGN', 2020): None, ('WLTW', 2022): None, ('DISCK', 2022): None,
    ('DISCA', 2022): None}


def norm(s):
    s = re.sub(r"[^a-z0-9 ]", ' ', str(s).lower().replace('&', ' ').replace("'", ''))
    return ' '.join(w for w in s.split() if w not in STOP)


def removals(path):
    """Every row of the changes table with a removed company: date, ticker, name, reason."""
    t = open(path, encoding='utf-8').read()
    i = t.index('{| class="wikitable sortable" id="changes"')
    b = t[i:t.index('\n|}', i)]
    b = re.sub(r'<ref[^>]*/>', '', b)
    b = re.sub(r'<ref.*?</ref>|<!--.*?-->', '', b, flags=re.S)
    out = []
    for r in b.split('\n|-')[3:]:
        r = re.sub(r'\[\[(?:[^\]|]*\|)?([^\]]*)\]\]', r'\1', r)
        r = re.sub(r"\{\{[^}]*\}\}|'''?", '', r)
        c = [x.strip(' |') for x in re.split(r'\n\|\|?|\|\|', r)[1:]]
        d = pd.to_datetime(c[0], errors='coerce')
        if pd.notna(d) and len(c) >= 6 and c[4]:
            out.append((d, c[3].upper(), c[4], c[5]))
    return pd.DataFrame(out, columns=['date', 'tic', 'name', 'reason'])


def read_daily(src, gvkeys, cols, lo, hi):
    """Daily Compustat rows for some companies (None = all), straight from the quarterly files."""
    fs = [f for f in sorted(src.glob('compustat_daily_all_*.parquet'))
          if lo <= f.stem[-6:] <= hi]

    def one(f):
        t = pq.read_table(f, columns=cols)
        if gvkeys is not None:
            t = t.filter(pc.is_in(t['gvkey'].cast('string'), value_set=gvkeys))
        return t.to_pandas()
    with ThreadPoolExecutor(4) as ex:
        return pd.concat(list(ex.map(one, fs)), ignore_index=True)


def match(ev, src):
    """Attach gvkey/iid to each removal, using only data from before the effective date."""
    co = pd.read_parquet(src / 'compustat_company.parquet', columns=['gvkey', 'conm']).astype(str)
    se = pd.read_parquet(src / 'compustat_security.parquet', columns=['gvkey', 'iid', 'tic']).astype(str)
    names, tics = dict(zip(co.gvkey, co.conm.map(norm))), {}
    for g, t in zip(se.gvkey, se.tic):
        tics.setdefault(g, set()).add(str(t).split('.')[0])
    ev = ev.assign(q=ev.date.sub(pd.Timedelta(days=1)).dt.to_period('Q').astype(str).str.lower())
    rows = []
    for q, E in ev.groupby('q'):
        qs = [str(pd.Period(q.upper(), 'Q') - 1).lower(), q]
        d = read_daily(src, None, ['gvkey', 'iid', 'datadate', 'prccd', 'cshoc', 'cshtrd'], *qs)
        d['datadate'] = pd.to_datetime(d['datadate'])
        for c in ('prccd', 'cshoc', 'cshtrd'):
            d[c] = pd.to_numeric(d[c], errors='coerce').astype(float)
        d['cap'], d['dv'] = d.prccd * d.cshoc, d.prccd * d.cshtrd
        for i, e in E.iterrows():
            w = d[(d.datadate < e.date) & (d.datadate >= e.date - pd.Timedelta(days=30))]
            w = w.groupby(['gvkey', 'iid']).agg(cap=('cap', 'median'), dv=('dv', 'median')).reset_index()
            w['gvkey'], w['iid'] = w.gvkey.astype(str), w.iid.astype(str)
            w = w[w.cap >= 1e8]
            n = norm(e['name'])
            best = (0, None, None)
            if (e.tic, e.date.year) in HAND:
                h = HAND[(e.tic, e.date.year)]
                k = w[w.gvkey == h].sort_values('dv', ascending=False) if h else w.iloc[:0]
                rows.append((i, h if len(k) else None, k.iid.iloc[0] if len(k) else None, names.get(h, ''),
                             9 if len(k) else 0))
                continue
            for g, k in w.sort_values('dv', ascending=False).groupby('gvkey', sort=False):
                c = names.get(g, '')
                s = difflib.SequenceMatcher(None, n, c).ratio()
                if n and c and (c.startswith(n + ' ') or n.startswith(c + ' ')):
                    s = max(s, 0.9)
                same = e.tic in tics.get(g, ())
                if (s >= 0.8 or (same and s >= 0.5)) and s + 0.3 * same > best[0]:
                    best = (s + 0.3 * same, g, k.iid.iloc[0])
            rows.append((i, best[1], best[2], names.get(best[1], ''), round(best[0], 2)))
    r = pd.DataFrame(rows, columns=['i', 'gvkey', 'iid', 'cs_name', 'score']).set_index('i')
    ev = ev.join(r)
    dup = ev.gvkey.notna() & ev.duplicated(['gvkey', 'date'])
    ev.loc[dup, 'gvkey'] = None
    return ev


def spy_prices():
    import yfinance as yf
    h = yf.Ticker('SPY').history(start='2006-01-01', end='2026-10-15', auto_adjust=False)
    h.index = h.index.tz_localize(None).normalize()
    return pd.DataFrame({'open': h['Open'] * h['Adj Close'] / h['Close'], 'close': h['Adj Close']})


def clustered(x, g):
    x = np.asarray(x, float)
    s = pd.Series(x - x.mean()).groupby(np.asarray(g)).sum()
    return x.mean() / (np.sqrt((s ** 2).sum()) / len(x))


def trades(ev, src, spy, hold, lo='2006q4', hi='2026q4', at_close=False):
    """One row per tradeable removal, plus its daily growth of 1 from entry (after costs)."""
    keys = __import__('pyarrow').array(sorted(set(ev.gvkey.dropna())), type='string')
    d = read_daily(src, keys, ['gvkey', 'iid', 'datadate', 'prccd', 'prcod', 'prchd', 'prcld', 'cshtrd', 'ajexdi',
                               'trfd', 'exchg'], lo, hi)
    d['date'] = pd.to_datetime(d['datadate'])
    for c in ('prccd', 'prcod', 'prchd', 'prcld', 'cshtrd', 'ajexdi', 'trfd', 'exchg'):
        d[c] = pd.to_numeric(d[c], errors='coerce').astype(float)
    d = d[d.prccd > 0]
    d['sec'] = d.gvkey.astype(str) + '_' + d.iid.astype(str)
    by = {k: g.drop_duplicates('date').set_index('date').sort_index() for k, g in d.groupby('sec')}
    se = pd.read_parquet(src / 'compustat_security.parquet').astype({'gvkey': str, 'iid': str})
    co = pd.read_parquet(src / 'compustat_company.parquet').astype({'gvkey': str}).set_index('gvkey')
    se = se.drop_duplicates(['gvkey', 'iid']).set_index(['gvkey', 'iid'])
    cal, out, paths = spy.index, [], {}
    for i, e in ev[ev.gvkey.notna()].iterrows():
        g = by.get(f'{e.gvkey}_{e.iid}')
        k = cal.searchsorted(e.date) + DELAY
        why = None
        if g is None or k >= len(cal):
            why = 'no prices'
        else:
            d0, pre = cal[k], g[g.index < cal[k]].tail(20)
            if d0 not in g.index or len(pre) < 10 or pre.index[-1] < cal[k - 5]:
                why = 'stopped trading before entry'
            elif pre.prccd.iloc[-1] < 1 or (pre.prccd * pre.cshtrd).mean() < 1e5:
                why = 'too small to trade'
        if why:
            out.append({'i': i, 'status': why})
            continue
        f = g.trfd.replace(0, np.nan).ffill().bfill().fillna(1) / g.ajexdi.replace(0, np.nan).ffill().bfill().fillna(1)
        c, o = g.prccd * f, (g.prccd * f if at_close else (g.prcod * f).fillna(g.prccd * f))
        fp = f.loc[pre.index]
        sp = np.nanmedian(corwin_schultz((pre.prchd * fp).values, (pre.prcld * fp).values, (pre.prccd * fp).values))
        one = (sp if np.isfinite(sp) else 0.01) / 2 + FX
        days = cal[k:k + hold + 1]
        p = c.reindex(days).ffill() / o.loc[d0] * (1 - one)
        end = c.index[-1]
        if end < days[-1]:                      # stopped trading during the hold: bought out, or died
            s = se.loc[(e.gvkey, e.iid)] if (e.gvkey, e.iid) in se.index else None
            r = str((s.dlrsni if s is not None and pd.notna(s.dlrsni) else co.dlrsn.get(e.gvkey)))
            if r in PERFORMANCE_DELIST:
                p[p.index > end] *= 1 + SHUMWAY['nyse_amex' if g.exchg.iloc[-1] in NYSE_AMEX else 'other']
                p = p.iloc[:p.index.get_loc(end) + 2]
            else:
                p = p.loc[:end]
        p.iloc[-1] *= 1 - one
        b = spy.close.loc[p.index[-1]] / spy.open.loc[d0] - 1
        out.append({'i': i, 'status': 'ok', 'entry': d0, 'exit': p.index[-1], 'ret': p.iloc[-1] - 1, 'spy': b,
                    'ex': p.iloc[-1] - 1 - b, 'price': pre.prccd.iloc[-1]})
        paths[i] = p
    return ev.join(pd.DataFrame(out).set_index('i')), paths


def book(paths, spy, lo, hi):
    """Equal amount in every event, bought and held; days with nothing held earn SPY."""
    days = spy.loc[lo:hi].index
    V = pd.DataFrame({i: p.reindex(days) for i, p in paths.items()})
    prev = V.shift(1)
    first = V.notna() & prev.isna()
    prev = prev.where(~first, 1.0).where(V.notna())
    r = (V.sum(axis=1) / prev.sum(axis=1) - 1).where(V.notna().any(axis=1), spy.close.pct_change().loc[days])
    n = V.notna().sum(axis=1)
    return r.fillna(0), n


def stats(r):
    e = (1 + r).cumprod()
    return e.iloc[-1] ** (252 / len(r)) - 1, r.mean() / r.std() * np.sqrt(252), (e / e.cummax() - 1).min()


def report(T, paths, spy, label):
    ok = T[T.status == 'ok']
    rows = []
    for lab, a, z in (('2007-2015', '2007', '2015'), ('2016-2025', '2016', '2026'), ('all', '2007', '2026')):
        x = ok[(ok.entry >= f'{a}-01-01') & (ok.entry <= f'{z}-12-31')]
        r, n = book({i: paths[i] for i in ok.index}, spy, f'{a}-02-01', f'{z}-12-31')
        c, s, dd = stats(r)
        bc, bs, bd = stats(spy.close.pct_change().loc[r.index].fillna(0))
        w = x.sort_values('ex', ascending=False).ex
        rows.append({'test': label, 'period': lab, 'n': len(x), 'mean excess': x.ex.mean(), 'median': x.ex.median(),
                     'beat SPY': (x.ex > 0).mean(), 't': clustered(x.ex, x.entry.dt.to_period('M').astype(str)),
                     'mean without 5 best': w.iloc[5:].mean(), 'book CAGR': c, 'SPY CAGR': bc, 'book Sharpe': s,
                     'SPY Sharpe': bs, 'book max DD': dd, 'SPY max DD': bd, 'avg positions': n[n > 0].mean()})
    return pd.DataFrame(rows)
