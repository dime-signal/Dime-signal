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
MARKET_CURRENCY = {
    "US": "USD",
    "TH": "THB",
}

SUFFIX_CURRENCY = {
    ".HK": "HKD",
    ".SI": "SGD",
    ".T": "JPY",
    ".DE": "EUR",
    ".PA": "EUR",
    ".L": "GBP",
    ".BK": "THB",
}

FALLBACK_FX_TO_THB = {
    "THB": 1.0,
    "USD": 34.50,
    "HKD": 4.45,
    "JPY": 0.23,   # ต่อ 1 JPY
    "SGD": 25.80,
    "EUR": 37.50,
    "GBP": 44.20,
}

def infer_currency(symbol: str, market: str) -> str:
    sym = symbol.upper()
    for suffix, ccy in SUFFIX_CURRENCY.items():
        if sym.endswith(suffix):
            return ccy
    return MARKET_CURRENCY.get(market.upper(), "USD")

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
                val = float(hist["Close"].dropna().iloc[-1])
                if val > 0:
                    rates[ccy] = val
        except Exception:
            pass
    return rates

WATCHLIST: list[tuple[str, str, str]] = [
    # อเมริกา (US)
    ("AAPL", "US", "Apple"),
    ("MSFT", "US", "Microsoft"),
    ("NVDA", "US", "NVIDIA"),
    ("VOO", "US", "Vanguard S&P 500 ETF"),
    ("QQQ", "US", "Invesco QQQ ETF"),
    # ไทย (SET)
    ("TISCO.BK", "TH", "TISCO Financial"),
    ("MFC.BK", "TH", "MFC Asset Management"),
    ("PTT.BK", "TH", "PTT"),
    ("ADVANC.BK", "TH", "AIS"),
    # เอเชีย (HK / SG / JP)
    ("0700.HK", "ASIA", "Tencent (HK)"),
    ("0941.HK", "ASIA", "China Mobile (HK)"),
    ("D05.SI", "ASIA", "DBS Group (SG)"),
    ("7203.T", "ASIA", "Toyota (JP)"),
    # ยุโรป (EU)
    ("ASML.AS", "EU", "ASML (NL)"),
    ("SAP.DE", "EU", "SAP (DE)"),
    ("AZN.L", "EU", "AstraZeneca (UK)"),
]


def init_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS emitted_signals (
            idem_key TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            region TEXT NOT NULL,
            entry REAL NOT NULL,
            tp REAL NOT NULL,
            sl REAL NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def get_usd_thb_rate() -> float:
    try:
        hist = yf.Ticker("USDTHB=X").history(period="5d")
        if not hist.empty:
            val = float(hist["Close"].dropna().iloc[-1])
            if 25.0 <= val <= 45.0:
                return round(val, 2)
    except Exception:
        pass
    return 34.50


def fetch_history(symbol: str) -> pd.DataFrame | None:
    try:
        df = yf.download(
            symbol,
            period="8mo",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower)
        needed = {"open", "high", "low", "close"}
        if not needed.issubset(df.columns):
            return None
        df = df.dropna(subset=["open", "high", "low", "close"])
        return df if len(df) >= 60 else None
    except Exception:
        return None


def analyze_symbol(symbol: str, region: str, name: str, df: pd.DataFrame) -> dict[str, Any]:
    d = df.copy()
    d["ema50"] = d["close"].ewm(span=50, adjust=False).mean()

    delta = d["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi14"] = 100 - (100 / (1 + rs))

    tr = pd.concat(
        [
            d["high"] - d["low"],
            (d["high"] - d["close"].shift()).abs(),
            (d["low"] - d["close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["atr14"] = tr.rolling(14).mean()

    last = d.iloc[-1]
    bar_date = str(d.index[-1].date())
    close_p = float(last["close"])
    ema50 = float(last["ema50"]) if pd.notna(last["ema50"]) else close_p
    rsi14 = float(last["rsi14"]) if pd.notna(last["rsi14"]) else 50.0
    atr14 = float(last["atr14"]) if pd.notna(last["atr14"]) else max(close_p * 0.02, 0.01)

    sl_dist = max(atr14 * 1.5, close_p * 0.01)
    entry = round(close_p, 2)
    sl = round(max(0.01, entry - sl_dist), 2)
    tp = round(entry + sl_dist * 2.0, 2)

    is_buy = (close_p > ema50) and (35.0 <= rsi14 <= 65.0)
    status = "BUY_PULLBACK" if is_buy else ("WATCH_EMA" if close_p >= ema50 * 0.97 else "WAIT")

    return {
        "symbol": symbol,
        "region": region,
        "name": name,
        "bar_date": bar_date,
        "status": status,
        "setup": f"EMA50 {'เหนือเส้น' if close_p > ema50 else 'ต่ำกว่าเส้น'} | RSI {rsi14:.1f}",
        "entry": entry,
        "tp": tp,
        "sl": sl,
        "ema50": round(ema50, 2),
        "rsi14": round(rsi14, 1),
        "atr14": round(atr14, 2),
    }


def send_telegram(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text},
            timeout=10,
        )
    except Exception:
        pass


def main() -> None:
    usd_thb = get_usd_thb_rate()
    conn = init_db()
    results: list[dict[str, Any]] = []
    new_buy_alerts: list[str] = []

    try:
        for symbol, region, name in WATCHLIST:
            df = fetch_history(symbol)
            if df is None:
                continue
            item = analyze_symbol(symbol, region, name, df)
            results.append(item)

            if item["status"] == "BUY_PULLBACK":
                idem_key = f"{item['bar_date']}:{symbol}:BUY"
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO emitted_signals
                        (idem_key, symbol, region, entry, tp, sl, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        idem_key,
                        symbol,
                        region,
                        item["entry"],
                        item["tp"],
                        item["sl"],
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                conn.commit()
                if cur.rowcount > 0:
                    new_buy_alerts.append(
                        f"🟢 [{region}] {symbol} | เข้า {item['entry']} | TP {item['tp']} | SL {item['sl']} | {item['setup']}"
                    )
    finally:
        conn.close()

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "usd_thb": usd_thb,
        "count": len(results),
        "signals": results,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if new_buy_alerts:
        msg = (
            f"📡 สัญญาณ Swing Pullback ใหม่ ({len(new_buy_alerts)} รายการ)\n"
            f"เรทอ้างอิง USD/THB: {usd_thb:.2f}\n\n"
            + "\n".join(new_buy_alerts)
        )
        send_telegram(msg)
        print(msg)
    else:
        print(f"Scanned {len(results)} symbols. No new BUY_PULLBACK alerts.")


if __name__ == "__main__":
    main()
