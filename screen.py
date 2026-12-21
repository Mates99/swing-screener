"""Denný screening pre swing experiment na XTB (surfovací režim).

Beží na GitHub Actions po zatvorení amerického trhu. Stiahne celý americký trh
nad 2 mld. USD, spočíta pravidlá U, T a V pre každý titul a výsledok uloží
do results/. Ranný automat v Claude si potom stiahne jediný súbor.
"""
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

OUT = Path("results")
MIN_CAP = 2e9
MIN_AVG_VOL = 1_000_000
CHUNK = 100
FINALISTS_TO_CHECK = 20
EARNINGS_SCAN_DAYS = 45
BAD_NAME_WORDS = (" ETF", " Fund", " Notes", " Preferred", " Warrant", " Unit", " Right",
                  " Depositary Shares", " Debenture", " Trust Units")


LOG_LINES = []

# N1 podľa sektora (od 14.12.2026): technológie sa riadia QQQ, ostatné sektory
# svojím sektorovým ETF, neznámy sektor SPY.
SECTOR_ETF = {
    "Technology": "QQQ",
    "Consumer Discretionary": "XLY",
    "Finance": "XLF",
    "Industrials": "XLI",
    "Health Care": "XLV",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Energy": "XLE",
    "Consumer Staples": "XLP",
    "Basic Materials": "XLB",
    "Telecommunications": "XLC",
}
SEMAPHORE_ETFS = sorted(set(SECTOR_ETF.values()) - {"QQQ"})


def semaphore_etf(sector):
    return SECTOR_ETF.get(sector or "", "SPY")


def log(msg):
    print(msg, flush=True)
    LOG_LINES.append(f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {msg}")


NASDAQ_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
}


# ---------------------------------------------------------------- univerzum
def load_universe():
    """Všetky americké akcie nad 2 mld. USD z Nasdaq screenera. Pri chybe
    sa použije posledný uložený zoznam, aby beh nezlyhal úplne."""
    url = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=25000&download=true"
    headers = NASDAQ_HEADERS
    cache = OUT / "universe.csv"
    try:
        r = requests.get(url, headers=headers, timeout=60)
        r.raise_for_status()
        rows = r.json()["data"]["rows"]
        df = pd.DataFrame(rows)
        df["marketCap"] = pd.to_numeric(df["marketCap"], errors="coerce")
        df = df[df["marketCap"] >= MIN_CAP]
        df["symbol"] = df["symbol"].astype(str).str.strip()
        df = df[~df["symbol"].str.contains(r"[\^ ]", regex=True, na=True)]
        mask = df["name"].fillna("").apply(lambda n: any(w.lower() in n.lower() for w in BAD_NAME_WORDS))
        df = df[~mask]
        df = df[["symbol", "name", "marketCap", "sector", "industry", "country"]].drop_duplicates("symbol")
        df.to_csv(cache, index=False)
        return df, "nasdaq"
    except Exception as e:  # noqa: BLE001
        log(f"Nasdaq screener zlyhal: {e}")
        if cache.exists():
            return pd.read_csv(cache), "cache"
        raise


def yf_symbol(s):
    return s.replace("/", "-").replace(".", "-")


# ---------------------------------------------------------------- dáta
def download(tickers):
    frames = {}
    for i in range(0, len(tickers), CHUNK):
        part = tickers[i:i + CHUNK]
        for attempt in range(3):
            try:
                data = yf.download(part, period="14mo", interval="1d", group_by="ticker",
                                   auto_adjust=False, threads=True, progress=False)
                break
            except Exception as e:  # noqa: BLE001
                log(f"chunk {i}: pokus {attempt + 1} zlyhal: {e}")
                time.sleep(10 * (attempt + 1))
        else:
            continue
        for t in part:
            try:
                d = data[t] if len(part) > 1 else data
                if isinstance(d.columns, pd.MultiIndex):
                    d = d.droplevel(0, axis=1)
                d = d.dropna(subset=["Close"])
                if len(d) >= 200:
                    frames[t] = d
            except Exception:  # noqa: BLE001
                pass
        time.sleep(1.5)
    return frames


# ---------------------------------------------------------------- výpočty
def metrics(d):
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    ma20 = c.rolling(20).mean()
    ma50s = c.rolling(50).mean()
    below = (c < ma50s)[ma50s.notna()]
    # vek trendu = počet seáns od poslednej závierky pod MA50 (0 = dnes pod MA50)
    below_pos = [i for i, b in enumerate(below.to_numpy()) if b]
    trend_age = len(below) - 1 - below_pos[-1] if below_pos else 999
    last = c.iloc[-1]
    hi252 = h.iloc[-252:].max()
    lo252 = l.iloc[-252:].min()
    return {
        "date": d.index[-1].strftime("%Y-%m-%d"),
        "close": round(float(last), 2),
        "chg_pct": round(float(last / c.iloc[-2] - 1) * 100, 2),
        "prev_high": round(float(h.iloc[-2]), 2),
        "ma20": round(float(ma20.iloc[-1]), 2),
        "ma20_5ago": round(float(ma20.iloc[-6]), 2),
        "ma50": round(float(c.rolling(50).mean().iloc[-1]), 2),
        "ma200": round(float(c.rolling(200).mean().iloc[-1]), 2),
        "atr14": round(float(tr.iloc[-14:].mean()), 2),
        "avg_vol63": int(v.iloc[-63:].mean()),
        "hi252": round(float(hi252), 2),
        "lo252": round(float(lo252), 2),
        "ret252_pct": round(float(last / c.iloc[-252] - 1) * 100, 2) if len(c) >= 252 else None,
        "ret63_pct": round(float(last / c.iloc[-64] - 1) * 100, 2),
        "ret20_pct": round(float(last / c.iloc[-21] - 1) * 100, 2),
        "trend_age": int(trend_age),
    }


def regime(frames, sym):
    d = frames[sym]
    c = d["Close"]
    ma50 = c.rolling(50).mean()
    below = [bool(c.iloc[-k] < ma50.iloc[-k]) for k in (1, 2)]
    veto = (below[0] and below[1]) or bool(c.iloc[-1] < 0.99 * ma50.iloc[-1])
    return {
        "close": round(float(c.iloc[-1]), 2),
        "ma50": round(float(ma50.iloc[-1]), 2),
        "vs_ma50_pct": round(float(c.iloc[-1] / ma50.iloc[-1] - 1) * 100, 2),
        "below_last2": below,
        "veto": veto,
        "ret63_pct": round(float(c.iloc[-1] / c.iloc[-64] - 1) * 100, 2),
        "ret20_pct": round(float(c.iloc[-1] / c.iloc[-21] - 1) * 100, 2),
    }


def evaluate(m, spy63):
    fails = []
    if m["avg_vol63"] < MIN_AVG_VOL: fails.append("U:objem")
    if m["close"] < 0.85 * m["hi252"]: fails.append("U:>15% pod maximom")
    if m["chg_pct"] > 8: fails.append("U:deň >+8%")
    if m["lo252"] > 0 and m["hi252"] > 4 * m["lo252"]: fails.append("U:divoký")
    if m["ret252_pct"] is not None and m["ret252_pct"] <= 0: fails.append("U:rok v strate")
    sito = not fails
    if not (m["close"] > m["ma50"] and m["close"] > m["ma200"]): fails.append("T1")
    if not m["ma20"] > m["ma20_5ago"]: fails.append("T2")
    if m["close"] > 1.10 * m["ma20"]: fails.append("T3")
    if m["atr14"] / m["close"] > 0.05: fails.append("T4")
    if not m["ret63_pct"] > spy63: fails.append("T5")
    # mladý a rýchly trend (od 22.10.2026)
    if m["trend_age"] > 40: fails.append("T6")                      # trend starší než ~2 mesiace
    if m["atr14"] / m["close"] < 0.025: fails.append("T7")           # príliš pomalý titul
    trigger = m["close"] > m["prev_high"]
    if not trigger: fails.append("V1")
    return sito, fails


def nasdaq_earnings_map(days=EARNINGS_SCAN_DAYS):
    """Kalendár výsledkov z Nasdaqu na najbližších `days` dní: ticker -> prvý dátum.
    Vracia aj podiel pracovných dní, ktoré sa podarilo načítať."""
    out, ok, total = {}, 0, 0
    today = datetime.now(timezone.utc).date()
    for i in range(days + 1):
        d = today + timedelta(days=i)
        if d.weekday() >= 5:
            continue
        total += 1
        try:
            r = requests.get(f"https://api.nasdaq.com/api/calendar/earnings?date={d.isoformat()}",
                             headers=NASDAQ_HEADERS, timeout=30)
            r.raise_for_status()
            rows = ((r.json() or {}).get("data") or {}).get("rows") or []
            ok += 1
            for row in rows:
                sym = yf_symbol(str(row.get("symbol", "")).strip())
                if sym and sym not in out:
                    out[sym] = d
        except Exception as e:  # noqa: BLE001
            log(f"Nasdaq kalendár {d}: {type(e).__name__}: {e}")
            if ok == 0 and total >= 5:
                log("Nasdaq kalendár neodpovedá ani na 5 dní, ďalšie dni preskakujem (výsledky z Yahoo).")
                break
        time.sleep(0.4)
    coverage = ok / total if total else 0
    log(f"Nasdaq kalendár výsledkov: {ok}/{total} dní načítaných, {len(out)} titulov")
    return out, coverage


def with_retry(fn, label, tries=3, wait=10):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            log(f"{label}: pokus {k + 1} zlyhal: {type(e).__name__}: {e}")
            if k < tries - 1:
                time.sleep(wait * (k + 1))
    return None


def revenue_growth_yoy(tk):
    """Medziročný rast tržieb za posledný kvartál z kvartálneho výkazu."""
    q = tk.quarterly_income_stmt
    if q is None or q.empty:
        return None
    row = next((r for r in ("Total Revenue", "Operating Revenue", "Revenue") if r in q.index), None)
    if row is None:
        return None
    ser = q.loc[row].dropna()
    if ser.empty:
        return None
    ser.index = pd.to_datetime(ser.index)
    ser = ser.sort_index(ascending=False)
    d0, v0 = ser.index[0], float(ser.iloc[0])
    prior = ser[(ser.index <= d0 - timedelta(days=330)) & (ser.index >= d0 - timedelta(days=400))]
    if prior.empty or float(prior.iloc[0]) <= 0:
        return None
    return round((v0 / float(prior.iloc[0]) - 1) * 100, 1)


def earnings_and_revenue(t, nasdaq_map, nasdaq_coverage):
    info = {"earnings_date": None, "bdays_to_earnings": None, "earnings_source": None,
            "revenue_growth_pct": None, "revenue_source": None}
    today = datetime.now(timezone.utc).date()
    tk = yf.Ticker(t)

    # Výsledky: 1) Nasdaq kalendár, 2) Yahoo kalendár, 3) mimo 45 dní, ak bol Nasdaq kompletný
    ed = nasdaq_map.get(t)
    if ed:
        info["earnings_source"] = "nasdaq"
    else:
        cal = with_retry(lambda: tk.calendar or {}, f"{t} Yahoo kalendár", tries=2)
        dates = (cal or {}).get("Earnings Date") or []
        dates = sorted(pd.to_datetime(x).date() for x in dates)
        dates = [x for x in dates if x >= today]
        if dates:
            ed = dates[0]
            info["earnings_source"] = "yahoo"
    if ed:
        info["earnings_date"] = ed.isoformat()
        info["bdays_to_earnings"] = int(np.busday_count(today, ed))
    elif nasdaq_coverage >= 0.9:
        info["earnings_source"] = f"nie je v najbližších {EARNINGS_SCAN_DAYS} dňoch"

    # Tržby: 1) kvartálny výkaz, 2) Yahoo info
    rg = with_retry(lambda: revenue_growth_yoy(tk), f"{t} kvartálny výkaz", tries=2)
    if rg is not None:
        info["revenue_growth_pct"], info["revenue_source"] = rg, "výkaz"
    else:
        val = with_retry(lambda: tk.info.get("revenueGrowth"), f"{t} Yahoo info", tries=2)
        if val is not None:
            info["revenue_growth_pct"], info["revenue_source"] = round(float(val) * 100, 1), "yahoo info"
    time.sleep(2)
    return info


# ---------------------------------------------------------------- hlavný beh
def main():
    OUT.mkdir(exist_ok=True)
    started = datetime.now(timezone.utc)
    uni, uni_source = load_universe()
    tickers = [yf_symbol(s) for s in uni["symbol"].astype(str)]
    log(f"univerzum: {len(tickers)} titulov ({uni_source})")

    frames = download(["SPY", "QQQ"] + SEMAPHORE_ETFS + tickers)
    if "SPY" not in frames or "QQQ" not in frames:
        log("Chýbajú SPY alebo QQQ, končím.")
        sys.exit(1)
    last_session = frames["SPY"].index[-1].strftime("%Y-%m-%d")
    # Ochrana pred neúplnými dátami: GitHub spúšťa naplánované behy aj o mnoho hodín
    # neskôr, niekedy až počas obchodovania. Ak posledná denná sviečka patrí dnešnej
    # seanse, ktorá sa ešte neskončila, výsledok sa neukladá a ostáva posledný beh po závierke.
    ny_now = datetime.now(ZoneInfo("America/New_York"))
    if last_session == ny_now.strftime("%Y-%m-%d") and (ny_now.hour, ny_now.minute) < (16, 15):
        log(f"Seansa {last_session} ešte beží (New York {ny_now:%H:%M}), výsledok neukladám.")
        sys.exit(0)
    spy, qqq = regime(frames, "SPY"), regime(frames, "QQQ")
    sem = {"SPY": spy, "QQQ": qqq}
    for etf in SEMAPHORE_ETFS:
        if etf in frames:
            sem[etf] = regime(frames, etf)
        else:
            log(f"Chýba sektorové ETF {etf}, jeho sektor sa riadi SPY.")

    meta = uni.assign(yf=[yf_symbol(s) for s in uni["symbol"].astype(str)]).set_index("yf")
    rows, stale = [], 0
    for t in tickers:
        if t not in frames:
            continue
        m = metrics(frames[t])
        if m["date"] != last_session:
            stale += 1
            continue
        sito, fails = evaluate(m, spy["ret63_pct"])
        rows.append({"ticker": t, "name": meta.at[t, "name"] if t in meta.index else "",
                     "market_cap_bn": round(float(meta.at[t, "marketCap"]) / 1e9, 2) if t in meta.index else None,
                     "sector": meta.at[t, "sector"] if t in meta.index else "",
                     **m, "rs63_pct": round(m["ret63_pct"] - spy["ret63_pct"], 2),
                     "rs20_pct": round(m["ret20_pct"] - spy["ret20_pct"], 2),
                     "sito": sito, "passed": not fails, "fails": ",".join(fails)})
        sector = rows[-1]["sector"]
        etf = semaphore_etf(sector) if semaphore_etf(sector) in sem else "SPY"
        rows[-1]["n1_etf"] = etf
        rows[-1]["n1_veto"] = sem[etf]["veto"]

    # Neprepisovať lepší výsledok horším: GitHub spúšťa behy s oneskorením a niekedy
    # Yahoo vráti staršiu seansu. Novšia seansa v uloženom výsledku vždy vyhráva.
    prev = {}
    try:
        prev = json.loads((OUT / "latest.json").read_text())
    except Exception:  # noqa: BLE001
        pass
    if prev.get("last_session", "") > last_session:
        log(f"Uložený výsledok má novšiu seansu {prev['last_session']} než tento beh ({last_session}), neukladám.")
        sys.exit(0)

    allm = pd.DataFrame(rows).sort_values("rs20_pct", ascending=False)

    passed = allm[allm["passed"]].head(FINALISTS_TO_CHECK)
    nasdaq_map, nasdaq_cov = nasdaq_earnings_map()
    time.sleep(30)  # pauza po hromadnom sťahovaní, aby Yahoo neodmietal ďalšie dotazy
    finalists = []
    for _, r in passed.iterrows():
        extra = earnings_and_revenue(r["ticker"], nasdaq_map, nasdaq_cov)
        # None = nepodarilo sa overiť (ranný beh overí vyhľadávaním), nie automaticky zamietnuté
        if extra["bdays_to_earnings"] is not None:
            f1 = extra["bdays_to_earnings"] >= 5
        elif extra["earnings_source"]:
            f1 = True
        else:
            f1 = None
        f2 = None if extra["revenue_growth_pct"] is None else extra["revenue_growth_pct"] > 0
        finalists.append({
            "ticker": r["ticker"], "name": r["name"], "sector": r["sector"],
            "n1_etf": r["n1_etf"], "n1_veto": bool(r["n1_veto"]),
            "market_cap_bn": r["market_cap_bn"], "band": "2-5 mld." if (r["market_cap_bn"] or 0) < 5 else "nad 5 mld.",
            "close": r["close"], "entry_cap": round(r["close"] * 1.02, 2),
            "sl_hint": round(r["close"] * 1.02 * 0.93, 2), "tp_hint": round(r["close"] * 1.02 * 1.12, 2),
            "rs63_pct": r["rs63_pct"], "ret63_pct": r["ret63_pct"], "atr_pct": round(r["atr14"] / r["close"] * 100, 2),
            "vs_ma20_pct": round((r["close"] / r["ma20"] - 1) * 100, 2),
            "vs_ma50_pct": round((r["close"] / r["ma50"] - 1) * 100, 2),
            "ret20_pct": r["ret20_pct"], "rs20_pct": r["rs20_pct"], "trend_age": int(r["trend_age"]),
            **extra, "F1_earnings_ok": f1, "F2_revenue_ok": f2,
        })

    prev_cov = (prev.get("data_quality") or {}).get("nasdaq_earnings_coverage", 0) or 0
    if prev.get("last_session") == last_session and prev_cov > nasdaq_cov:
        log(f"Uložený výsledok tej istej seansy má lepšie pokrytie Nasdaq ({prev_cov} > {nasdaq_cov:.2f}), neukladám.")
        sys.exit(0)
    allm.to_csv(OUT / "all.csv", index=False)

    fail_counts = {}
    for f in allm.loc[allm["sito"], "fails"]:
        if f:
            first = f.split(",")[0]
            fail_counts[first] = fail_counts.get(first, 0) + 1

    result = {
        "generated_utc": started.strftime("%Y-%m-%d %H:%M"),
        "last_session": last_session,
        "universe_source": uni_source,
        "funnel": {
            "universe": len(tickers),
            "evaluated_fresh": int(len(allm)),
            "stale": stale,
            "missing": len(tickers) - sum(1 for t in tickers if t in frames),
            "sito": int(allm["sito"].sum()),
            "passed_T_and_V": int(allm["passed"].sum()),
            "finalists_checked": len(finalists),
        },
        "first_fail_after_sito": dict(sorted(fail_counts.items(), key=lambda x: -x[1])),
        "N1": {"SPY": spy, "QQQ": qqq, "veto": spy["veto"] or qqq["veto"],
               "sectors": {k: v for k, v in sem.items()}, "sector_etf": SECTOR_ETF},
        "data_quality": {
            "nasdaq_earnings_coverage": round(nasdaq_cov, 2),
            "finalists_earnings_unknown": sum(1 for f in finalists if f["F1_earnings_ok"] is None),
            "finalists_revenue_unknown": sum(1 for f in finalists if f["F2_revenue_ok"] is None),
        },
        "finalists": finalists,
        # len na porovnanie: koho by vybralo poradie pred 21.10.2026 (bez T6/T7, podľa sily za 3 mesiace)
        "legacy_top": allm[allm["fails"].apply(lambda f: not [x for x in f.split(",") if x and x not in ("T6", "T7")])]
            .sort_values("rs63_pct", ascending=False).head(5)[["ticker", "close", "ret63_pct", "rs63_pct"]].to_dict("records"),
        "near_misses": allm[allm["sito"] & (allm["fails"].str.count(",") == 0) & ~allm["passed"]]
            .head(10)[["ticker", "close", "rs20_pct", "fails"]].to_dict("records"),
    }
    (OUT / "latest.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    log(json.dumps(result["funnel"]))
    log(json.dumps(result["data_quality"]))
    (OUT / "run_log.txt").write_text("\n".join(LOG_LINES[-400:]))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        log(f"BEH ZLYHAL: {type(e).__name__}: {e}")
        raise
    finally:
        OUT.mkdir(exist_ok=True)
        (OUT / "run_log.txt").write_text("\n".join(LOG_LINES[-400:]))
