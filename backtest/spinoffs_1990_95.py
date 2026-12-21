"""Phase 38: the spin-off rule, unchanged, on 1990-1995 (before EDGAR; the Phase 23 holdout starts May 1996).

Rules were written down and committed before any return was computed (only deals per year were counted).

Events: LSEG/SDC completed spin-offs with a US target, effective 1990-01-01 to 1995-12-31 (187 deals; the Form 10-12B
index does not exist this early, so the list differs from the one used in later years).
Matching: Compustat securities whose FIRST price date falls 45 days before to 90 days after the effective date (so the
company is newly listed) and is on or after 1990-01-15 (prices start 1990-01). Same 6-digit CUSIP, or name similarity
>= 0.80. The list is reviewed by name before returns are computed; HAND records corrections. No match = not traded.
Rule: day 0 = first price date; buy at the close 21 trading days later, hold 252 trading days; price >= $1 and average
daily dollar volume >= $100K over the prior 20 days; Corwin-Schultz half-spread + 0.15% FX each way; Shumway delisting
return if it dies for a performance reason.
Benchmark: S&P 500 total return index (^SP500TR; SPY only starts in 1993), same days.
Reported: n, mean/median excess, share beating the index, month-clustered t, mean without the 5 best; also without the
$100K volume rule (diagnostic, since $100K was worth more then); book (equal amounts, idle days in the index) CAGR,
Sharpe, max drawdown 1990-1996; pooled with the 1996-2026 trades.
Pre-written bar: PASS = mean excess > 0 AND the book beats the index on CAGR. With ~50 trades the standard error is
about 8-12 points, so a pass or fail alone settles little; the pooled t is the number to watch.
Known limits: about 15 US trades from 1988-1995 were already seen in the Phase 31 Datastream run; academic studies of spin-offs
covered years up to 1988, so the effect was already known by then to some investors.
"""
import difflib

import pandas as pd

from .index_deletions import norm, read_daily

HAND = {  # SDC target name -> 'gvkey_iid' (mostly since renamed), or None to drop; all fixed before any return was computed
    'Promus Cos Inc': '020423_01', 'Unitrin Inc(Teledyne Inc)': '021503_01', 'Chicago Milwaukee-RE Ppty': '022544_01',
    'Keene Corp(Bairnco Corp)': '022978_01', 'Alliant Techsystems': '023220_01', 'ESCO Electronics Corp': '023224_01',
    'Allied Advisory Inc': '023520_01', 'Collins Foods Inc': '023769_01', 'Tejas Power Corp,E-Z Serve': '023778_01',
    'Lawyers Title Insurance Co': '024503_01', 'Whittaker Bioproducts Inc': '024667_01',
    'Cellular Commun of Puerto Rico': '024979_01', 'GFC Financial Corp': '025061_01', 'GK Technologies Inc': '025405_01',
    'FM Properties Inc': '025462_01', 'INDRESCO Inc': '025647_01', 'ACX Technologies Inc': '026008_01',
    'Silver King Communications Inc': '026061_01', 'Alltrista Corp(Ball Corp)': '027980_01',
    'Anika Research Inc': '028209_01', 'DOVatron International': '028305_01', 'Phillips & Jacobs Inc': '028623_01',
    'Mental Health Management Inc': '028786_01', 'Marriott International Inc': '028930_01',
    'Litton Industries-Western Atla': '029849_01', 'McMoRan Oil & Gas Co': '030234_01',
    'Harris-Computer Systems Div': '030760_01', 'National Gaming Corp': '031058_01',
    'Knogo North America Inc(Knogo)': '031285_01', 'Republic Environmental Sys Inc': '031752_01',
    'US Industries Inc': '061534_01', 'TransPro Inc(Allen Group Inc)': '061376_01',
    'Transport Holdings(Travelers)': '061384_01', 'ITT Hartford Grp Inc(ITT Corp)': '061739_01',
    'ITT Destinations Inc': '061738_01',
    # the parent itself, wrong company with no right one in the window, or a tracking stock (no company was spun off)
    'AdvaCare Network Services Inc': None, 'Ramsay Managed Care Inc': None, 'Pittston Minerals Group': None}


def events(src):
    d = pd.read_excel(src / 'eikon/sdc_spinoffs_2026-10-19.xlsx', header=None)
    d = d[d[15] == 'United States']
    eff = pd.to_datetime(d[3].astype(str).str.extract(r'^\w+ (\w+ \d+ \d{4})')[0], format='%b %d %Y')
    d = pd.DataFrame({'eff': eff, 'name': d[10].astype(str), 'parent': d[17].astype(str), 'cusip': d[11].astype(str)})
    return d[(d.eff >= '1990-01-01') & (d.eff <= '1995-12-31')].sort_values('eff').reset_index(drop=True)


def match(ev, src):
    p = read_daily(src, None, ['gvkey', 'iid', 'datadate'], '1990q1', '1996q2')
    p['datadate'] = pd.to_datetime(p.datadate)
    first = p.groupby([p.gvkey.astype(str), p.iid.astype(str)]).datadate.min().rename('date').reset_index()
    first = first[first.date >= '1990-01-15']
    co = pd.read_parquet(src / 'compustat_company.parquet', columns=['gvkey', 'conm']).astype(str)
    se = pd.read_parquet(src / 'compustat_security.parquet', columns=['gvkey', 'iid', 'cusip']).astype(str)
    first = first.merge(co, on='gvkey').merge(se.drop_duplicates(['gvkey', 'iid']), on=['gvkey', 'iid'], how='left')
    first['n'] = first.conm.map(norm)
    out = []
    for i, e in ev.iterrows():
        if e['name'] in HAND:
            h = HAND[e['name']]
            c = first[(first.gvkey + '_' + first.iid) == h] if h else first.iloc[:0]
            out.append((i, *(c.iloc[0][['gvkey', 'iid', 'date', 'conm']] if len(c) else (None,) * 4), 9))
            continue
        w = first[(first.date >= e.eff - pd.Timedelta(days=45)) & (first.date <= e.eff + pd.Timedelta(days=90))]
        n, best = norm(e['name'].split('(')[0]), (0, None)
        for c in w.itertuples():
            s = difflib.SequenceMatcher(None, n, c.n).ratio()
            if n and c.n and (c.n.startswith(n + ' ') or n.startswith(c.n + ' ')):
                s = max(s, 0.9)
            s = 2.0 if str(c.cusip)[:6] == e.cusip[:6] else s
            if s > best[0]:
                best = (s, c)
        c = best[1]
        ok = best[0] >= 0.8
        out.append((i, *((c.gvkey, c.iid, c.date) if ok else (None, None, None)), c.conm if c else '', round(best[0], 2)))
    r = pd.DataFrame(out, columns=['i', 'gvkey', 'iid', 'date', 'cs_name', 'score']).set_index('i')
    ev = ev.join(r)
    ev.loc[ev.gvkey.notna() & ev.duplicated(['gvkey']), 'gvkey'] = None
    return ev


def index_tr():
    import yfinance as yf
    h = yf.Ticker('^SP500TR').history(start='1989-12-01', end='1997-12-31', auto_adjust=False)['Close']
    h.index = h.index.tz_localize(None).normalize()
    return pd.DataFrame({'open': h, 'close': h})


def run(src, results):
    from .index_deletions import book, clustered, stats, trades
    ix = index_tr()
    m = match(events(src), src)
    m = m[m.gvkey.notna()].assign(date=lambda x: pd.to_datetime(x.date), eff_date=lambda x: x.eff)
    T, paths = trades(m, src, ix, 252, '1990q1', '1997q2', at_close=True)
    ok = T[T.status == 'ok']
    mon = ok.entry.dt.to_period('M').astype(str)
    r, n = book(paths, ix, ok.entry.min(), ok.exit.max())
    b = ix.close.pct_change().loc[r.index].fillna(0)
    c, s, dd = stats(r)
    bc, bs, bd = stats(b)
    w = ok.ex.sort_values(ascending=False)
    out = {'n': len(ok), 'mean excess': ok.ex.mean(), 'median': ok.ex.median(), 'beat index': (ok.ex > 0).mean(),
           't': clustered(ok.ex, mon), 'mean without 5 best': w.iloc[5:].mean(), 'sd': ok.ex.std(), 'book CAGR': c,
           'index CAGR': bc, 'book Sharpe': s, 'index Sharpe': bs, 'book max DD': dd, 'index max DD': bd,
           'avg positions': n[n > 0].mean(), 'mean raw return': ok.ret.mean()}
    pd.DataFrame([out]).to_csv(results / 'spinoffs_1990_95.csv', index=False)
    return T, paths, out
