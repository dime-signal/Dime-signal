from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

DB_PATH = Path("data/signals_state.db")
OUT_PATH = Path("signals.json")

REGION_DEFAULT_CURRENCY: dict[str, str] = {
    "US": "USD",
    "TH": "THB",
    "SEA": "SGD",
    "ASIA": "HKD",
    "EU": "EUR",
}

SUFFIX_CURRENCY: dict[str, str] = {
    ".BK": "THB",
    ".SI": "SGD",
    ".HK": "HKD",
    ".T": "JPY",
    ".DE": "EUR",
    ".PA": "EUR",
    ".AS": "EUR",
    ".L": "GBP",
}

FALLBACK_FX_TO_THB: dict[str, float] = {
    "THB": 1.0,
    "USD": 34.50,
    "HKD": 4.45,
    "JPY": 0.23,   # ต่อ 1 JPY
    "SGD": 25.80,
    "EUR": 37.50,
    "GBP": 44.20,
}

WATCHLIST: list[tuple[str, str, str]] = [
    # =========================================================
    # 1. ไทย (TH) - 50 ตัว (ฐาน SET50 / .BK -> THB)
    # =========================================================
    ("ADVANC.BK", "TH", "AIS"),
    ("AOT.BK", "TH", "AOT"),
    ("AWC.BK", "TH", "Asset World Corp"),
    ("BANPU.BK", "TH", "Banpu"),
    ("BBL.BK", "TH", "Bangkok Bank"),
    ("BDMS.BK", "TH", "Bangkok Dusit Medical"),
    ("BEM.BK", "TH", "Bangkok Expressway and Metro"),
    ("BGRIM.BK", "TH", "B.Grimm Power"),
    ("BH.BK", "TH", "Bumrungrad Hospital"),
    ("BJC.BK", "TH", "Berli Jucker"),
    ("BLA.BK", "TH", "Bangkok Life Assurance"),
    ("BTS.BK", "TH", "BTS Group"),
    ("CBG.BK", "TH", "Carabao Group"),
    ("CCET.BK", "TH", "Cal-Comp Electronics"),
    ("COM7.BK", "TH", "Com7"),
    ("CPALL.BK", "TH", "CP ALL"),
    ("CPF.BK", "TH", "Charoen Pokphand Foods"),
    ("CPN.BK", "TH", "Central Pattana"),
    ("CRC.BK", "TH", "Central Retail"),
    ("DELTA.BK", "TH", "Delta Electronics"),
    ("EA.BK", "TH", "Energy Absolute"),
    ("EGCO.BK", "TH", "Electricity Generating"),
    ("GLOBAL.BK", "TH", "Siam Global House"),
    ("GPSC.BK", "TH", "Global Power Synergy"),
    ("GULF.BK", "TH", "Gulf Energy Development"),
    ("HMPRO.BK", "TH", "Home Product Center"),
    ("ICHI.BK", "TH", "Ichitan Group"),
    ("INTUCH.BK", "TH", "Intouch Holdings"),
    ("IVL.BK", "TH", "Indorama Ventures"),
    ("KBANK.BK", "TH", "Kasikornbank"),
    ("KCE.BK", "TH", "KCE Electronics"),
    ("KKP.BK", "TH", "Kiatnakin Phatra Bank"),
    ("KTB.BK", "TH", "Krungthai Bank"),
    ("KTC.BK", "TH", "Krungthai Card"),
    ("LH.BK", "TH", "Land and Houses"),
    ("MFC.BK", "TH", "MFC Asset Management"),
    ("MINT.BK", "TH", "Minor International"),
    ("MTC.BK", "TH", "Muangthai Capital"),
    ("OR.BK", "TH", "PTT Oil and Retail"),
    ("OSP.BK", "TH", "Osotspa"),
    ("PTT.BK", "TH", "PTT"),
    ("PTTEP.BK", "TH", "PTT Exploration and Production"),
    ("RATCH.BK", "TH", "Ratch Group"),
    ("SAWAD.BK", "TH", "Srisawad Corporation"),
    ("SCB.BK", "TH", "SCB X"),
    ("SCC.BK", "TH", "Siam Cement"),
    ("SCGP.BK", "TH", "SCG Packaging"),
    ("TIDLOR.BK", "TH", "Ngern Tid Lor"),
    ("TISCO.BK", "TH", "TISCO Financial"),
    ("TRUE.BK", "TH", "True Corporation"),
    # =========================================================
    # 2. อเมริกา (US) - 30 ตัว (Dow Jones / Mega Cap -> USD)
    # =========================================================
    ("AAPL", "US", "Apple"),
    ("MSFT", "US", "Microsoft"),
    ("NVDA", "US", "NVIDIA"),
    ("AMZN", "US", "Amazon"),
    ("GOOGL", "US", "Alphabet"),
    ("META", "US", "Meta Platforms"),
    ("TSLA", "US", "Tesla"),
    ("JPM", "US", "JPMorgan Chase"),
    ("V", "US", "Visa"),
    ("MA", "US", "Mastercard"),
    ("UNH", "US", "UnitedHealth"),
    ("JNJ", "US", "Johnson & Johnson"),
    ("PG", "US", "Procter & Gamble"),
    ("HD", "US", "Home Depot"),
    ("MCD", "US", "McDonald's"),
    ("KO", "US", "Coca-Cola"),
    ("PEP", "US", "PepsiCo"),
    ("COST", "US", "Costco"),
    ("DIS", "US", "Disney"),
    ("IBM", "US", "IBM"),
    ("CSCO", "US", "Cisco"),
    ("CRM", "US", "Salesforce"),
    ("HON", "US", "Honeywell"),
    ("CAT", "US", "Caterpillar"),
    ("GS", "US", "Goldman Sachs"),
    ("AXP", "US", "American Express"),
    ("AMGN", "US", "Amgen"),
    ("MRK", "US", "Merck"),
    ("VOO", "US", "Vanguard S&P 500 ETF"),
    ("QQQ", "US", "Invesco QQQ ETF"),
    # =========================================================
    # 3. เอเชียตะวันออกเฉียงใต้ (SEA) - 10 ตัว (.SI -> SGD)
    # =========================================================
    ("D05.SI", "SEA", "DBS Group"),
    ("O39.SI", "SEA", "OCBC Bank"),
    ("U11.SI", "SEA", "United Overseas Bank"),
    ("Z74.SI", "SEA", "Singtel"),
    ("C38U.SI", "SEA", "CapitaLand Integrated Commercial Trust"),
    ("A17U.SI", "SEA", "CapitaLand Ascendas REIT"),
    ("BN4.SI", "SEA", "Keppel"),
    ("S68.SI", "SEA", "Singapore Exchange"),
    ("C6L.SI", "SEA", "Singapore Airlines"),
    ("STE.SI", "SEA", "ST Engineering"),
    # =========================================================
    # 4. ทวีปเอเชีย (ASIA) - 15 ตัว (HK: .HK -> HKD, JP: .T -> JPY)
    # =========================================================
    ("0700.HK", "ASIA", "Tencent (HK)"),
    ("0941.HK", "ASIA", "China Mobile (HK)"),
    ("9988.HK", "ASIA", "Alibaba (HK)"),
    ("1299.HK", "ASIA", "AIA Group (HK)"),
    ("0005.HK", "ASIA", "HSBC Holdings (HK)"),
    ("3690.HK", "ASIA", "Meituan (HK)"),
    ("1810.HK", "ASIA", "Xiaomi (HK)"),
    ("2318.HK", "ASIA", "Ping An Insurance (HK)"),
    ("0388.HK", "ASIA", "HKEX (HK)"),
    ("7203.T", "ASIA", "Toyota Motor (JP)"),
    ("6758.T", "ASIA", "Sony Group (JP)"),
    ("8306.T", "ASIA", "Mitsubishi UFJ Financial (JP)"),
    ("9984.T", "ASIA", "SoftBank Group (JP)"),
    ("6861.T", "ASIA", "Keyence (JP)"),
    ("8035.T", "ASIA", "Tokyo Electron (JP)"),
    # =========================================================
    # 5. ยุโรป (EU) - 10 ตัว (EUR / GBP)
    # =========================================================
    ("ASML.AS", "EU", "ASML Holding"),
    ("MC.PA", "EU", "LVMH"),
    ("OR.PA", "EU", "L'Oreal"),
    ("SAP.DE", "EU", "SAP"),
    ("SIE.DE", "EU", "Siemens"),
    ("ALV.DE", "EU", "Allianz"),
    ("AZN.L", "EU", "AstraZeneca"),
    ("SHEL.L", "EU", "Shell"),
    ("HSBA.L", "EU", "HSBC"),
    ("ULVR.L", "EU", "Unilever"),
]


def resolve_currency(symbol: str, region: str) -> str:
    sym = symbol.upper()
    for suffix, ccy in SUFFIX_CURRENCY.items():
        if sym.endswith(suffix):
            return ccy
    return REGION_DEFAULT_CURRENCY.get(region.upper(), "USD")


def fetch_fx_to_thb() -> dict[str, float]:
    rates = FALLBACK_FX_TO_THB.copy()
    pairs = {
        "USD": "USDTHB=X",
        "HKD": "HKDTHB=X",
        "JPY": "JPYTHB=X",
        "SGD": "SGDTHB=X",
        "EUR": "EURTHB=X",
        "GBP": "GBPTHB=X",
    }
    for ccy, ticker in pairs.items():
        try:
            hist = yf.Ticker(ticker).history(period="5d")
            if not hist.empty:
                close_series = hist["Close"].dropna()
                if not close_series.empty:
                    val = float(close_series.iloc[-1])
                    if val > 0:
                        rates[ccy] = round(val, 4)
        except Exception:
            pass
    return rates


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def analyze_ticker(
    symbol: str,
    region: str,
    name: str,
    fx_rates: dict[str, float],
) -> dict[str, Any] | None:
    currency = resolve_currency(symbol, region)
    rate_to_thb = float(fx_rates.get(currency, FALLBACK_FX_TO_THB.get(currency, 1.0)))

    try:
        hist = yf.Ticker(symbol).history(period="6mo", interval="1d")
    except Exception:
        return None

    if hist is None or hist.empty or len(hist) < 55:
        return None

    close = hist["Close"].dropna()
    low = hist["Low"].dropna()
    high = hist["High"].dropna()
    if len(close) < 55:
        return None

    entry = float(close.iloc[-1])
    if entry <= 0:
        return None

    ema20 = float(compute_ema(close, 20).iloc[-1])
    ema50 = float(compute_ema(close, 50).iloc[-1])
    rsi14 = float(compute_rsi(close, 14).iloc[-1]) if not np.isnan(compute_rsi(close, 14).iloc[-1]) else 50.0

    recent_low = float(low.tail(15).min())
    recent_high = float(high.tail(40).max())

    if entry > ema50 and ema20 >= ema50 * 0.98 and abs(entry - ema20) / ema20 <= 0.035 and rsi14 <= 62:
        status = "BUY_PULLBACK"
    elif entry > ema50 and (entry - ema20) / ema20 <= 0.09:
        status = "WATCH_EMA"
    else:
        status = "WAIT"

    stop_candidate = min(entry * 0.94, recent_low * 0.99)
    stop = round(max(stop_candidate, entry * 0.85), 4)
    if stop >= entry:
        stop = round(entry * 0.95, 4)

    target_candidate = max(entry * 1.12, recent_high)
    target = round(target_candidate, 4)

    decimals = 0 if currency == "JPY" else 2
    entry_fmt = round(entry, decimals)
    stop_fmt = round(stop, decimals)
    target_fmt = round(target, decimals)

    return {
        "ticker": symbol,
        "symbol": symbol,
        "region": region,
        "name": name,
        "currency": currency,
        "entry": entry_fmt,
        "price": entry_fmt,
        "price_thb": round(entry * rate_to_thb, 2),
        "stop": stop_fmt,
        "target": target_fmt,
        "ema20": round(ema20, decimals),
        "ema50": round(ema50, decimals),
        "rsi14": round(rsi14, 1),
        "status": status,
    }


def init_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sent_signals (
            ticker TEXT NOT NULL,
            status TEXT NOT NULL,
            sent_date TEXT NOT NULL,
            PRIMARY KEY (ticker, status, sent_date)
        )
        """
    )
    conn.commit()
    return conn


def send_telegram_alert(signals: list[dict[str, Any]], conn: sqlite3.Connection) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("Skip Telegram: missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID")
        return

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    fresh_buys: list[dict[str, Any]] = []

    for s in signals:
        if s.get("status") != "BUY_PULLBACK":
            continue
        cur = conn.execute(
            "SELECT 1 FROM sent_signals WHERE ticker = ? AND status = ? AND sent_date = ?",
            (s["ticker"], s["status"], today),
        )
        if cur.fetchone() is None:
            fresh_buys.append(s)

    if not fresh_buys:
        print("Telegram: no new BUY_PULLBACK signals to send")
        return

    lines = [f"📊 *Dime BUY_PULLBACK Alerts* ({today})", ""]
    region_labels = {
        "TH": "ไทย",
        "US": "อเมริกา",
        "SEA": "เอเชียตะวันออกเฉียงใต้",
        "ASIA": "ทวีปเอเชีย",
        "EU": "ยุโรป",
    }

    for s in fresh_buys[:25]:
        zone = region_labels.get(s["region"], s["region"])
        lines.append(
            f"• *{s['ticker']}* ({zone}) — {s['entry']} {s['currency']} "
            f"(≈฿{s['price_thb']:,.0f}) | SL {s['stop']} | TP {s['target']}"
        )

    message = "\n".join(lines)
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
        json={
            "chat_id": chat_id,
            "text": message,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        },
        timeout=20,
    )
    resp.raise_for_status()

    for s in fresh_buys:
        conn.execute(
            "INSERT OR IGNORE INTO sent_signals (ticker, status, sent_date) VALUES (?, ?, ?)",
            (s["ticker"], s["status"], today),
        )
    conn.commit()
    print(f"Telegram sent: {len(fresh_buys)} signals")


def main() -> None:
    fx_rates = fetch_fx_to_thb()
    results: list[dict[str, Any]] = []

    for symbol, region, name in WATCHLIST:
        item = analyze_ticker(symbol, region, name, fx_rates)
        if item is not None:
            results.append(item)

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "updated_at": now_iso,
        "usd_thb": fx_rates.get("USD", FALLBACK_FX_TO_THB["USD"]),
        "fx_to_thb": fx_rates,
        "counts": {
            "total": len(results),
            "BUY_PULLBACK": sum(1 for x in results if x["status"] == "BUY_PULLBACK"),
            "WATCH_EMA": sum(1 for x in results if x["status"] == "WATCH_EMA"),
            "WAIT": sum(1 for x in results if x["status"] == "WAIT"),
        },
        "signals": results,
    }

    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH} with {len(results)} signals")

    conn = init_db()
    try:
        send_telegram_alert(results, conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
