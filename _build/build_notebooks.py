"""Build the six option notebooks and the main comparison notebook from the course template.

Usage: python build_notebooks.py <project folder> [FINAL strategy name]
Every notebook gets the same helper code and the same rule code, so an option's numbers match across notebooks.
"""
import copy
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell

ROOT = Path(sys.argv[1])
FINAL = sys.argv[2] if len(sys.argv) > 2 else "C. Trend following"   # what the selection rule picked on 2017-2025

# ----------------------------------------------------------------------------------------------------------------
# Code shared by every notebook

UNIVERSE_CELL = '''# EDIT: the assets your strategy may hold, as Yahoo Finance tickers (stocks, ETFs, crypto, anything liquid)
# Fixed before any test: one or two liquid funds per asset class, plus bitcoin. All have prices since 2015.
UNIVERSE = ["SPY", "QQQ", "IWM",      # US stocks: large companies, the tech-heavy Nasdaq 100, small companies
            "EFA", "EEM",             # stocks in other developed markets and in emerging markets
            "VNQ",                    # US real estate
            "TLT", "IEF", "LQD",      # long and intermediate US Treasury bonds, investment-grade corporate bonds
            "GLD", "DBC",             # gold, broad commodities
            "BTC-USD"]                # bitcoin

# EDIT: a simple benchmark that fits your strategy, as {ticker: weight}
BENCHMARK = {"SPY": 0.6, "IEF": 0.4}  # the classic 60/40 portfolio of stocks and bonds'''

HELPERS = '''# EDIT: your strategy. First the building blocks that every option shares, then the rule of this notebook.
from functools import lru_cache

LOOKBACKS = (30, 91, 182, 365)   # 1, 3, 6 and 12 months, in rows: every row of the price table is one calendar day
VOL_WINDOW = 91                  # about 3 months of daily returns, for volatility and correlation
TARGET_VOL = 0.10                # yearly volatility above which a rule cuts its positions

def rebalance_day(asof, freq):
    """The last rebalance day on or before `asof`: W = each Friday, M = each month-end, D = every day."""
    asof = pd.Timestamp(asof).normalize()
    if freq == "W":
        return pd.offsets.Week(weekday=4).rollback(asof)
    if freq == "M":
        return pd.offsets.MonthEnd().rollback(asof)
    return asof

def history(day, assets):
    """The last year of prices up to `day`. An asset without a full year of prices sits out."""
    return prices_asof(day)[list(assets)].iloc[-(max(LOOKBACKS) + 1):].dropna(axis=1)

def vol(px):
    """Yearly volatility of each asset over the last 3 months, from calendar-day returns as in the scoring."""
    return px.pct_change().iloc[-VOL_WINDOW:].std() * np.sqrt(365)

def trend_score(px):
    """Share of the 1, 3, 6 and 12-month returns that are positive: 0 = falling on every horizon, 1 = rising on all."""
    return sum((px.iloc[-1] > px.iloc[-1 - n]).astype(float) for n in LOOKBACKS) / len(LOOKBACKS)

@lru_cache(maxsize=None)   # shortcut: assumes the prices are not reloaded in the same session; if they are, re-run this cell
def _weights_on(rule, day, assets):
    px = history(day, assets)
    if len(px) <= max(LOOKBACKS) or px.empty:
        return {}                                               # less than a year of prices: all cash
    return {t: float(w) for t, w in rule(px).items() if np.isfinite(w) and w != 0}

def positions(rule, asof, freq, assets=UNIVERSE):
    """Weights set by `rule` on the last rebalance day and held until the next one, so it trades only on rebalance days."""
    return dict(_weights_on(rule, rebalance_day(asof, freq), tuple(assets)))
'''

RULES = {
    "weights_equal": '''
def weights_equal(px):
    """Option A, 1/N: the same share of capital in every asset."""
    return pd.Series(1.0 / px.shape[1], index=px.columns)
''',
    "weights_risk_parity": '''
def weights_risk_parity(px):
    """Option B, risk parity: shares proportional to 1 / volatility, so each asset brings a similar amount of risk."""
    inverse = 1 / vol(px)
    return inverse / inverse.sum()
''',
    "weights_trend": '''
def weights_trend(px):
    """Option C, trend following: each asset's 1/N share times its trend score. The rest stays in cash."""
    return trend_score(px) / px.shape[1]
''',
    "weights_dual_momentum": '''
def weights_dual_momentum(px, top=3):
    """Option D, dual momentum: the `top` assets by average 1/3/6/12-month return, each only if that return is positive."""
    momentum = sum(px.iloc[-1] / px.iloc[-1 - n] - 1 for n in LOOKBACKS) / len(LOOKBACKS)
    return pd.Series(1.0 / top, index=momentum[momentum > 0].nlargest(top).index)
''',
    "weights_vol_managed_spy": '''
def weights_vol_managed_spy(px):
    """Option E, volatility-managed SPY: SPY only, cut when its volatility is above the target, never borrowing."""
    return pd.Series({"SPY": min(1.0, TARGET_VOL / vol(px)["SPY"])})
''',
    "weights_combined": '''
def weights_combined(px, short=False):
    """Option F: risk parity shares times the trend score; the whole portfolio is cut when its volatility is above the target."""
    w = weights_risk_parity(px) * (2 * trend_score(px) - 1 if short else trend_score(px))
    if w.abs().sum() == 0:
        return w                                                # nothing is rising: all cash
    cov = px.pct_change().iloc[-VOL_WINDOW:].cov() * 365
    return w * min(1.0, TARGET_VOL / np.sqrt(w @ cov @ w))      # only ever scales down, so it never borrows
''',
    "weights_combined_long_short": '''
def weights_combined_long_short(px):
    """Variant of F: an asset falling on most horizons (trend score below one half) is sold short."""
    return weights_combined(px, short=True)
''',
}

OPTION_TAIL = '''
def get_positions(asof):
    """Return {ticker: weight} to hold from the close of day `asof` until the next day: option __KEY__, rebalanced __FREQWORD__."""
    return positions(__RULE__, asof, "__FREQ__")

get_positions("2025-12-31")
'''

MAIN_TAIL = '''
NO_BTC = [t for t in UNIVERSE if t != "BTC-USD"]

STRATEGIES = {   # name: (weight rule, rebalance frequency, assets). The six options first, then the variants we tried.
    "A. 1/N":                              (weights_equal, "M", UNIVERSE),
    "B. Risk parity":                      (weights_risk_parity, "W", UNIVERSE),
    "C. Trend following":                  (weights_trend, "W", UNIVERSE),
    "D. Dual momentum":                    (weights_dual_momentum, "M", UNIVERSE),
    "E. Vol-managed SPY":                  (weights_vol_managed_spy, "W", UNIVERSE),
    "F. Trend + risk parity + vol target": (weights_combined, "W", UNIVERSE),
    "A without BTC":                       (weights_equal, "M", NO_BTC),
    "B without BTC":                       (weights_risk_parity, "W", NO_BTC),
    "C without BTC":                       (weights_trend, "W", NO_BTC),
    "D without BTC":                       (weights_dual_momentum, "M", NO_BTC),
    "F without BTC":                       (weights_combined, "W", NO_BTC),
    "F rebalanced daily":                  (weights_combined, "D", UNIVERSE),
    "F rebalanced monthly":                (weights_combined, "M", UNIVERSE),
    "F long/short":                        (weights_combined_long_short, "W", UNIVERSE),
}
OPTIONS = list(STRATEGIES)[:6]
FINAL = "__FINAL__"   # picked by our selection rule (see the text above) on 2017-2025 data only

def get_positions(asof):
    """Return {ticker: weight} to hold from the close of day `asof` until the next day: the FINAL strategy."""
    rule, freq, assets = STRATEGIES[FINAL]
    return positions(rule, asof, freq, assets)

get_positions("2025-12-31")
'''

SELF_CHECK = '''# Our look-ahead check: the positions for a day must not change when every price after that day is deleted.
# The four days are four market states: the late-2018 sell-off, the March 2020 crash, the 2022 bear market, the April 2025 tariff shock.
_all_prices = _PRICES
try:
    for day in ["2018-12-21", "2020-03-20", "2022-06-17", "2025-04-11"]:
        _weights_on.cache_clear()
        with_all = get_positions(day)
        _PRICES = _all_prices.loc[:day]
        _weights_on.cache_clear()
        without_later = get_positions(day)
        _PRICES = _all_prices
        assert without_later == with_all, f"look-ahead on {day}"
        print(day, {t: round(w, 3) for t, w in with_all.items()})
finally:
    _PRICES = _all_prices
    _weights_on.cache_clear()
print("OK: no look-ahead. Deleting later prices changes no position.")
'''

COMPARE = '''# Every option and variant we tried, scored with the course rules on the development period only. We never score 2026.
SUBPERIODS = [("2017", "2019"), ("2020", "2021"), ("2022", "2023"), ("2024", "2025")]

def sharpe(r):
    return (r.mean() * 365 - RF) / (r.std() * np.sqrt(365))

def evaluate(fn):
    """The course summary for one strategy, plus Calmar, market-model alpha and beta, and the Sharpe ratio of each sub-period."""
    d, s = score(DEV_START, TRAIN_END, fn)
    fit = regress(d["return"] - RF / 365, (bdaily["return"] - RF / 365).to_frame("beta"), 365)
    s["calmar ratio"] = s["annual return"] / -s["max drawdown"]
    s["alpha (market model)"], s["alpha t-stat"] = fit.loc["alpha (per year)"]
    s["beta"] = fit.loc["beta", "estimate"]
    s.update({f"sharpe {a}-{b[2:]}": sharpe(d["return"][a:b]) for a, b in SUBPERIODS})
    return s, d["equity"]

results, equity = {}, {}
for name, (rule, freq, assets) in STRATEGIES.items():
    results[name], equity[name] = evaluate(lambda asof: positions(rule, asof, freq, assets))
for name, pos in {"Benchmark 60/40": BENCHMARK, "SPY only": {"SPY": 1.0}}.items():
    results[name], equity[name] = evaluate(lambda asof: pos)
table = pd.DataFrame(results).T
table.loc["Benchmark 60/40", ["alpha (market model)", "alpha t-stat"]] = np.nan   # the benchmark regressed on itself says nothing

print(f"Table 1: the six options and two benchmarks, {DEV_START} to {TRAIN_END}, best Sharpe ratio first")
display(table.loc[OPTIONS + ["Benchmark 60/40", "SPY only"]].sort_values("sharpe ratio", ascending=False).round(3))
print(f"Table 2: the other variants. In total we tried {len(STRATEGIES)} strategies, plus the 2 benchmarks.")
display(table.loc[list(STRATEGIES)[6:]].sort_values("sharpe ratio", ascending=False).round(3))

# Our selection rule, fixed before we saw these tables.
eligible = table.loc[list(STRATEGIES)].query("`max drawdown` > -0.25")
close = eligible[eligible["sharpe ratio"] >= eligible["sharpe ratio"].max() - 0.05]
worst_subperiod = close[[c for c in table.columns if c.startswith("sharpe 20")]].min(axis=1)
print(f"The selection rule picks: {worst_subperiod.idxmax()}. FINAL in our strategy cell: {FINAL}.")
'''

CHART = '''# Value of 1 invested in each option and in the benchmark. Log scale: equal percentage moves look the same size.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # fixed order, checked for colour-blind readers
curves = pd.DataFrame({name: equity[name] for name in OPTIONS + ["Benchmark 60/40"]})
ax = curves.plot(figsize=(10, 4.5), logy=True, linewidth=1.5, color=COLORS + ["#666666"],
                 title=f"Development period {DEV_START} to {TRAIN_END}: value of 1 invested (log scale)")
ax.set_yticks([1, 2, 3, 5, 10], labels=["1", "2", "3", "5", "10"])
ax.minorticks_off()
ax.grid(color="#e7e7e7", linewidth=0.8)
ax.set_axisbelow(True)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, ncol=2, fontsize=9);
'''

# ----------------------------------------------------------------------------------------------------------------
# Text for the reader (the lecturer)

SOURCES = {
    "MOP": "Moskowitz, Ooi & Pedersen (2012), [Time Series Momentum](https://papers.ssrn.com/abstract=2089463), Journal of Financial Economics",
    "HOP": "Hurst, Ooi & Pedersen (2017), [A Century of Evidence on Trend-Following Investing](https://www.aqr.com/insights/research/journal-article/a-century-of-evidence-on-trend-following-investing), Journal of Portfolio Management",
    "FABER": "Faber (2007), [A Quantitative Approach to Tactical Asset Allocation](https://papers.ssrn.com/abstract=962461), Journal of Wealth Management",
    "MM": "Moreira & Muir (2017), [Volatility-Managed Portfolios](https://www.nber.org/papers/w22208), Journal of Finance",
    "HARVEY": "Harvey, Hoyle, Korgaonkar, Rattray, Sargaison & Van Hemert (2018), [The Impact of Volatility Targeting](https://people.duke.edu/~charvey/Research/Published_Papers/P135_The_impact_of.pdf), Journal of Portfolio Management",
    "AFP": "Asness, Frazzini & Pedersen (2012), [Leverage Aversion and Risk Parity](https://www.aqr.com/insights/research/journal-article/leverage-aversion-and-risk-parity), Financial Analysts Journal",
    "DGU": "DeMiguel, Garlappi & Uppal (2009), [Optimal Versus Naive Diversification](https://lbsresearch.london.edu/id/eprint/407), Review of Financial Studies",
    "ANTONACCI": "Antonacci (2014), Dual Momentum Investing, McGraw-Hill",
    "KK": "Keller & Keuning (2018), [Defensive Asset Allocation](https://indexswingtrader.blogspot.com/2018/07/announcing-defensive-asset-allocation.html)",
    "LT": "Liu & Tsyvinski (2021), [Risks and Returns of Cryptocurrency](https://www.nber.org/papers/w24877), Review of Financial Studies",
    "BLP": "Bailey & López de Prado (2014), [The Deflated Sharpe Ratio](https://papers.ssrn.com/abstract=2460551), Journal of Portfolio Management",
}


def cite(*keys):
    return "\n".join(f"- {SOURCES[k]}." for k in keys)


STATES_F = '''| Market state | How we define it | What the strategy does | Why |
|---|---|---|---|
| Calm uptrend | most assets rising on most horizons; portfolio volatility below 10% a year | invested in many assets at once, with less in the volatile ones | each asset class earns its own risk premium, and diversification keeps the swings small |
| Turbulent | portfolio volatility above 10% a year, estimated from the last 3 months of returns and correlations | cuts every position until the portfolio is back at 10% | volatility comes in clusters, and high-volatility periods do not pay more (Moreira & Muir 2017) |
| An asset in a downtrend | its 1, 3, 6 and 12-month returns turn negative | its share moves to cash, a quarter at a time as each horizon turns | trends tend to persist for months (Moskowitz, Ooi & Pedersen 2012) |
| Broad bear market, as in 2022 | most assets falling at the same time | mostly cash, plus whatever still rises | stocks and bonds can fall together; then only cash is safe |'''

STATES_C = '''| Market state | How we define it | What the strategy does | Why |
|---|---|---|---|
| Uptrend | the asset's 1, 3, 6 and 12-month returns are all positive | holds its full 1/12 share | trends tend to persist for months (Moskowitz, Ooi & Pedersen 2012) |
| Choppy, no clear trend | some horizons positive, some negative | holds part of its share (1/4, 1/2 or 3/4) and keeps the rest in cash | a partial position limits the cost of false signals, but each switch in and out costs a little |
| Downtrend | all four horizons negative | holds none of it; its share waits in cash at the risk-free rate | limits long, deep losses: on bitcoin it lost about half as much as 1/N in 2018 and under a third as much in 2022 |
| Broad bear market, as in 2022 | most assets falling at the same time | mostly cash, plus whatever still rises (commodities in 2022) | stocks and bonds can fall together; then only cash is safe |
| Sudden crash, as in March 2020 | prices fall sharply within days | cuts each falling asset a quarter at a time as its horizons turn negative; on 20 March 2020, a month after the peak, it held no stocks at all and about 77% cash | the short horizons react first and the longer ones confirm, so the first days of a crash are not avoided |'''

POINTER = "This is one of the six options our group compared. The side-by-side comparison and our final choice are in our main notebook."

MD_OPTIONS = {
    "A": f'''## Option A: 1/N (equal weight)

**Rule.** Hold the same share of capital, 1/12, in each of the twelve assets at all times. The weights never change, so after the first day this option does not trade.

**Why it might earn a return worth its risk.** It spreads capital across asset classes without estimating anything. DeMiguel, Garlappi & Uppal (2009) find that none of 14 optimized portfolio models consistently beats 1/N out of sample, because their estimation errors cost more than the optimization gains.

**Market states.** It does not react to them: it stays fully invested in calm and in turbulent markets, so it takes every crash in full. It is the baseline the other options have to beat.

**Source.**
{cite("DGU")}

{POINTER}''',
    "B": f'''## Option B: risk parity (inverse volatility)

**Rule.** Every Friday at the close, give each asset a share proportional to 1 / its volatility over the last 3 months. The shares add up to 100%.

**Why it might earn a return worth its risk.** Each asset then brings a similar amount of risk, so neither stocks nor bitcoin dominate the swings of the portfolio. Asness, Frazzini & Pedersen (2012) argue that low-risk assets such as bonds pay more per unit of risk, because many investors would rather buy risky assets than borrow.

**Market states.** When an asset turns turbulent, its share shrinks and the calmer assets get more. But the option is always fully invested, so when stocks and bonds fall together, as in 2022, it has nowhere to hide.

**Source.**
{cite("AFP")}

{POINTER}''',
    "C": f'''## Option C: trend following

**Rule.** Every Friday at the close, give each asset its 1/12 share times its trend score: the fraction of its 1, 3, 6 and 12-month returns that are positive (0, 0.25, 0.5, 0.75 or 1). Whatever is not invested stays in cash.

**Why it might earn a return worth its risk.** Assets that have risen over the past months tend to keep rising for a while. This holds in stocks, bonds, commodities and currencies over more than a century of data (Moskowitz, Ooi & Pedersen 2012; Hurst, Ooi & Pedersen 2017), and in cryptocurrencies (Liu & Tsyvinski 2021). Four horizons instead of one avoid betting on a single lookback period; Faber (2007) uses a 10-month average.

**Market states.** In an uptrend it is invested. As an asset's horizons turn negative, its share moves to cash a quarter at a time. In a long bear market, such as 2022, it ends up mostly in cash. In choppy markets without a trend it loses a little on each switch in and out.

**Sources.**
{cite("MOP", "HOP", "FABER", "LT")}

{POINTER}''',
    "D": f'''## Option D: dual momentum

**Rule.** At each month-end, rank the assets by their average 1, 3, 6 and 12-month return. Hold the top three, one third of capital each, but only those whose average return is positive; otherwise that third stays in cash.

**Why it might earn a return worth its risk.** It combines relative momentum (recent winners tend to keep beating the others) with absolute momentum (stay out of assets that are falling).

**Market states.** In trending markets it concentrates in the three strongest assets; when nothing is rising it moves to cash. Holding only three assets makes it more volatile, and it loses when market leadership changes suddenly.

**Sources.**
{cite("ANTONACCI", "KK")}

{POINTER}''',
    "E": f'''## Option E: volatility-managed SPY

**Rule.** Hold only SPY, with a weight of 10% divided by SPY's volatility over the last 3 months, capped at 100%, and reset every Friday at the close. The rest stays in cash.

**Why it might earn a return worth its risk.** Volatility comes in clusters, but returns do not rise with it, so holding less when volatility is high raises the return per unit of risk (Moreira & Muir 2017; Harvey et al. 2018).

**Market states.** The calmer the market, the larger the position, up to 100%. When volatility jumps, as in March 2020, the position is cut sharply. It holds a single asset, so it gets no help from diversification.

**Sources.**
{cite("MM", "HARVEY")}

{POINTER}''',
    "F": f'''## Option F: trend + risk parity + volatility target

**Rule.** Every Friday at the close:
1. give each asset a risk parity share, proportional to 1 / its volatility over the last 3 months;
2. multiply that share by the asset's trend score, the fraction of its 1, 3, 6 and 12-month returns that are positive;
3. if the volatility of the resulting portfolio, estimated from the last 3 months of returns and correlations, is above 10% a year, cut every position until it is 10%.

It never borrows: the shares add up to at most 100%, and the rest is cash.

**Why it might earn a return worth its risk.** It uses the three ways to raise a Sharpe ratio: diversification (risk parity), a signal (trend following) and cutting risk at the right time (the volatility target).

**Market states.**

{STATES_F}

**Sources.**
{cite("AFP", "MOP", "HOP", "FABER", "MM", "HARVEY")}

{POINTER}''',
}

MD_MAIN = f'''## Our strategy

**Summary.** Our strategy is trend following across twelve liquid assets from different asset classes: US, international and emerging-market stocks, US real estate, Treasury and corporate bonds, gold, broad commodities and bitcoin. Each asset can take at most 1/12 of the capital, and it gets that full share only when its price has risen over each of the past 1, 3, 6 and 12 months. For each of those horizons on which its price has fallen, a quarter of its share moves to cash, which earns the risk-free rate. So the strategy is fully invested when everything is rising, and mostly in cash when most markets fall at once, as in 2022. It resets its positions once a week, at Friday's close, and it never borrows and never sells short. We expect it to earn a return worth its risk because trends in asset prices tend to persist for months, in stocks, bonds, commodities and currencies over more than a century (Moskowitz, Ooi & Pedersen 2012; Hurst, Ooi & Pedersen 2017) and in cryptocurrencies (Liu & Tsyvinski 2021), while cutting falling assets keeps the deep losses small.

**Market states.**

{STATES_C}

**The six options we compared.** All of them choose from the same twelve assets (E uses only SPY), never borrow, and pay the same costs.

| | Option | Rule | Rebalance | Source |
|---|---|---|---|---|
| A | 1/N | the same share in every asset | monthly | DeMiguel, Garlappi & Uppal (2009) |
| B | Risk parity | shares proportional to 1 / 3-month volatility | weekly | Asness, Frazzini & Pedersen (2012) |
| C | Trend following | 1/N share times the trend score, the rest in cash | weekly | Moskowitz, Ooi & Pedersen (2012); Hurst, Ooi & Pedersen (2017); Faber (2007) |
| D | Dual momentum | top 3 by average 1/3/6/12-month return, only if positive | monthly | Antonacci (2014); Keller & Keuning (2018) |
| E | Vol-managed SPY | SPY, cut when its volatility is above 10% a year | weekly | Moreira & Muir (2017) |
| F | Trend + risk parity + vol target | B's shares times C's trend score, cut when the portfolio is above 10% volatility | weekly | all of the above; Harvey et al. (2018) |

**How we chose, fixed before we looked at any result.** Among the strategies with a maximum drawdown better than −25% over 2017–2025, the one with the highest Sharpe ratio. If two are within 0.05 of each other, the one whose worst sub-period Sharpe ratio is higher. The parameters are common values from the literature (1, 3, 6 and 12-month horizons, 3-month volatility, a 10% volatility target), and we did not tune them. We tried 14 strategies, and all of them are in the tables at the end of this notebook, because the best of many backtests looks better than it is (Bailey & López de Prado 2014). We never scored 2026.

**What we found** (numbers from the tables at the end, rounded).
- Before testing, our favourite was F, which combines all three ideas. It had the smallest drawdown of all, about −9%, but its Sharpe ratio of about 0.61 was below the 60/40 benchmark's 0.63. Risk parity gave the largest share of its money to bonds, which fell when interest rates rose in 2022, and very little to bitcoin, the asset with the strongest trends in this period.
- The rule picked C: a Sharpe ratio of about 1.04, a maximum drawdown of about −10%, and a market-model alpha of about 5% a year with a t-statistic of about 2.5.
- D had a higher Sharpe ratio, about 1.20, but its maximum drawdown of about −39% ruled it out.
- C's main risk is its dependence on bitcoin. About half of its return over 2017–2025 came from bitcoin, a quarter of it in 2017 alone. Without bitcoin, its Sharpe ratio falls to about 0.55.
- The trend rule cut bitcoin step by step as it fell. On bitcoin, C lost about half as much as 1/N in 2018 (−4% of capital against −8%) and under a third as much in 2022 (−2% against −7%).
- The cuts are gradual, though: in early 2018 C still held most of its bitcoin share while bitcoin was already 30–50% below its peak.

**Sources.**
{cite("DGU", "AFP", "MOP", "HOP", "FABER", "ANTONACCI", "KK", "MM", "HARVEY", "LT", "BLP")}'''

# ----------------------------------------------------------------------------------------------------------------
# Assembly

OPTIONS = [  # key, file, rule functions it needs, the rule, rebalance frequency
    ("A", "Opsi_A_1N.ipynb", ["weights_equal"], "weights_equal", "M"),
    ("B", "Opsi_B_RiskParity.ipynb", ["weights_risk_parity"], "weights_risk_parity", "W"),
    ("C", "Opsi_C_Trend.ipynb", ["weights_trend"], "weights_trend", "W"),
    ("D", "Opsi_D_DualMomentum.ipynb", ["weights_dual_momentum"], "weights_dual_momentum", "M"),
    ("E", "Opsi_E_VolManagedSPY.ipynb", ["weights_vol_managed_spy"], "weights_vol_managed_spy", "W"),
    ("F", "Opsi_F_Gabungan.ipynb", ["weights_risk_parity", "weights_combined"], "weights_combined", "W"),
]
FREQ_WORD = {"W": "weekly", "M": "monthly", "D": "daily"}
OLD_DEV = 'DEV_START = "2022-01-01"'
NEW_DEV = 'DEV_START = "2017-01-01"   # from here every rule has a full year of prices for every asset'

template = nbformat.read(ROOT / "Final_Project_Template.ipynb", as_version=4)


def index_of(nb, start):
    """Index of the one cell whose source starts with `start` (the factor-model cell has no id in the template)."""
    hits = [i for i, c in enumerate(nb.cells) if c.source.startswith(start)]
    assert len(hits) == 1, (start, hits)
    return hits[0]


def build(path, strategy_code, intro_md, extra_cells):
    nb = copy.deepcopy(template)
    nb.cells[index_of(nb, "# EDIT: the assets")].source = UNIVERSE_CELL
    nb.cells[index_of(nb, "# EDIT: your strategy")].source = strategy_code
    dev = nb.cells[index_of(nb, "# EDIT the start date")]
    assert OLD_DEV in dev.source
    dev.source = dev.source.replace(OLD_DEV, NEW_DEV)
    nb.cells.insert(index_of(nb, "# EDIT: your strategy"), new_markdown_cell(intro_md))
    after = index_of(nb, "# DO NOT EDIT: risk adjustment with factor models") + 1
    nb.cells[after:after] = [new_code_cell(src) for src in extra_cells]
    nbformat.validate(nb)
    nbformat.write(nb, path)
    print("wrote", path.name)


for key, filename, needed, rule, freq in OPTIONS:
    tail = (OPTION_TAIL.replace("__KEY__", key).replace("__RULE__", rule)
            .replace("__FREQ__", freq).replace("__FREQWORD__", FREQ_WORD[freq]))
    code = HELPERS + "".join(RULES[name] for name in needed) + tail
    build(ROOT / filename, code, MD_OPTIONS[key], [SELF_CHECK])

main_code = HELPERS + "".join(RULES.values()) + MAIN_TAIL.replace("__FINAL__", FINAL)
build(ROOT / "Final_Project_GroupX.ipynb", main_code, MD_MAIN, [SELF_CHECK, COMPARE, CHART])
