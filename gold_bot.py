import io
import os
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import mplfinance as mpf
import pandas as pd
import requests
from google import genai
from google.genai import errors

# Configuration (loaded from GitHub Secrets / Environment)
INSTRUMENT = "XAU_USD"
GRANULARITY = "M5"
CSV_FILE = "xauusd_24h_5m.csv"
IST = ZoneInfo("Asia/Kolkata")

OANDA_API_KEY = os.environ["OANDA_API_KEY"]
OANDA_ACCOUNT_ID = os.environ.get("OANDA_ACCOUNT_ID", "").strip()

raw_base = os.environ.get("OANDA_BASE_URL", "").strip()
OANDA_BASE_URL = (
    raw_base.rstrip("/")
    if raw_base.startswith(("https://", "http://"))
    else "https://api-fxpractice.oanda.com"
)

TELEGRAM_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

# Primary model first, followed by backups (duplicates removed while preserving order)
GEMINI_FALLBACK_MODELS = list(
    dict.fromkeys([
        GEMINI_MODEL,
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ])
)

DYNAMIC_5M_GOLD_PROMPT_TEMPLATE = """Analyze the newly closed 5m Gold (XAU/USD) candle on OANDA right now.
Use only the provided 5m candle and indicator values: EMA(9), EMA(21), VWAP, RSI(14), and ATR(14).
Do NOT hardcode fixed point targets—estimate dynamic point potential from ATR(14), nearby swings/EMAs/VWAP, and momentum.

Candle & Indicator Snapshot (UTC+5:30 / IST):
- Timestamp: {timestamp_ist}
- OHLC: O {open_px:.3f}, H {high_px:.3f}, L {low_px:.3f}, C {close_px:.3f}
- Quotes / Spread: SELL {sell_px_str} | BUY {buy_px_str} | Spread {spread_str}
- EMA(9): {ema9:.4f} | EMA(21): {ema21:.4f} | VWAP: {vwap:.4f}
- RSI(14): {rsi14:.4f} | ATR(14): {atr14:.4f}
- Recent Swing High / Low (last 24 bars): {swing_high:.3f} / {swing_low:.3f}

Give ONLY:
1. Signal: BUY / SELL / NO_TRADE (signal alert only—no hold management or live order execution).
2. Levels & Dynamic Point Potential:
   - If BUY or SELL:
     * Entry / Trigger Level: exact price or candle-close condition
     * Dynamic SL: ~1x–1.5x ATR(14) or structural invalidation
     * Dynamic TP1 & TP2: approximate points from entry based on ATR multiples and room before the next swing/EMA/VWAP level
   - If NO_TRADE:
     * Active Entry / SL / TP: None
     * Watch Levels: next upside/downside candle-close triggers (e.g., EMA(9), EMA(21), or recent swing high/low) that would flip the bias, plus the rough ATR-based SL and TP1/TP2 point potential if one of those watch triggers fires.
3. 2-bullet reason: Price vs EMA(9)/EMA(21)/VWAP, plus RSI(14) and ATR(14) context.
"""


def is_weekend_closed(now_utc: datetime) -> bool:
    """Spot XAU/USD trades Sun 22:00/23:00 UTC to Fri 22:00 UTC (varies with US DST)."""
    wd = now_utc.weekday()  # Mon=0 ... Sun=6
    if wd == 5:
        return True
    if wd == 4 and now_utc.hour >= 22:
        return True
    if wd == 6 and now_utc.hour < 22:
        return True
    return False


def fetch_and_update_csv() -> pd.DataFrame:
    """Fetches completed M5 XAU_USD candles from OANDA v20 and rolls the 24h CSV."""
    url = f"{OANDA_BASE_URL}/v3/instruments/{INSTRUMENT}/candles"
    headers = {"Authorization": f"Bearer {OANDA_API_KEY}"}
    params = {
        "granularity": GRANULARITY,
        "count": 300,
        "price": "M",
    }

    resp = requests.get(url, headers=headers, params=params, timeout=15)
    resp.raise_for_status()
    candles = resp.json().get("candles", [])

    rows = []
    for c in candles:
        if not c.get("complete", False):
            continue
        mid = c["mid"]
        rows.append(
            {
                "Timestamp": pd.to_datetime(c["time"], utc=True),
                "Open": float(mid["o"]),
                "High": float(mid["h"]),
                "Low": float(mid["l"]),
                "Close": float(mid["c"]),
                "Volume": int(c["volume"]),
            }
        )

    if not rows:
        return pd.DataFrame()

    df_new = pd.DataFrame(rows).set_index("Timestamp").sort_index()

    if os.path.exists(CSV_FILE):
        df_old = pd.read_csv(CSV_FILE, index_col=0, parse_dates=True)
        df_old.index = pd.to_datetime(df_old.index, utc=True)
        df = pd.concat([df_old, df_new])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    else:
        df = df_new

    cutoff = df.index.max() - pd.Timedelta(hours=24)
    df = df[df.index >= cutoff]
    df.to_csv(CSV_FILE)
    return df


def fetch_live_quotes() -> dict[str, float] | None:
    """Returns bid, ask, mid, and spread from OANDA pricing, or None."""
    if not OANDA_ACCOUNT_ID:
        return None

    url = f"{OANDA_BASE_URL}/v3/accounts/{OANDA_ACCOUNT_ID}/pricing"
    headers = {"Authorization": f"Bearer {OANDA_API_KEY}"}
    params = {"instruments": INSTRUMENT}

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=15)
        resp.raise_for_status()
        prices = resp.json().get("prices", [])
        if not prices:
            return None
        top = prices[0]
        bids = top.get("bids", [])
        asks = top.get("asks", [])
        if not bids or not asks:
            return None
        bid = float(bids[0]["price"])
        ask = float(asks[0]["price"])
        return {
            "bid": bid,
            "ask": ask,
            "mid": round((bid + ask) / 2.0, 3),
            "spread": round(ask - bid, 3),
        }
    except requests.RequestException as exc:
        print(f"Live quote lookup skipped ({exc})")
        return None


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Computes EMA(9), EMA(21), session VWAP, RSI(14), and ATR(14)."""
    out = df.copy()
    out["EMA9"] = out["Close"].ewm(span=9, adjust=False).mean()
    out["EMA21"] = out["Close"].ewm(span=21, adjust=False).mean()

    # Session VWAP anchored to the start of the latest UTC trading day in the window
    latest_utc_day = out.index.max().normalize()
    day_mask = out.index >= latest_utc_day
    tp = (out["High"] + out["Low"] + out["Close"]) / 3.0
    vol = out["Volume"].replace(0, 1)
    out["VWAP"] = out["Close"]
    out.loc[day_mask, "VWAP"] = (
        (tp.loc[day_mask] * vol.loc[day_mask]).cumsum() / vol.loc[day_mask].cumsum()
    )

    # Wilder-style RSI(14)
    delta = out["Close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, 1e-9)
    out["RSI14"] = 100.0 - (100.0 / (1.0 + rs))

    # Wilder-style ATR(14)
    prev_close = out["Close"].shift(1)
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    return out


def build_snapshot(df: pd.DataFrame, quotes: dict[str, float] | None) -> dict:
    latest = df.iloc[-1]
    recent = df.tail(24)
    ts_ist = df.index.max().tz_convert(IST).strftime("%Y-%m-%d %H:%M:%S IST")

    return {
        "timestamp_ist": ts_ist,
        "open_px": float(latest["Open"]),
        "high_px": float(latest["High"]),
        "low_px": float(latest["Low"]),
        "close_px": float(latest["Close"]),
        "sell_px_str": f"{quotes['bid']:.3f}" if quotes else "N/A",
        "buy_px_str": f"{quotes['ask']:.3f}" if quotes else "N/A",
        "spread_str": f"{quotes['spread']:.3f}" if quotes else "N/A",
        "ema9": float(latest["EMA9"]),
        "ema21": float(latest["EMA21"]),
        "vwap": float(latest["VWAP"]),
        "rsi14": float(latest["RSI14"]),
        "atr14": float(latest["ATR14"]),
        "swing_high": float(recent["High"].max()),
        "swing_low": float(recent["Low"].min()),
    }


def evaluate_signal_with_gemini(prompt: str) -> str:
    """Calls Gemini with automatic fallback across models if one is unavailable or overloaded."""
    if not GEMINI_API_KEY:
        return "Signal: NO_TRADE (GEMINI_API_KEY not configured)"

    client = genai.Client(api_key=GEMINI_API_KEY)
    last_error = None

    for model_name in GEMINI_FALLBACK_MODELS:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                print(f"Signal evaluated using model: {model_name}")
                return (response.text or "").strip()
            except errors.ServerError as exc:
                # 503 UNAVAILABLE / 500 internal errors -> quick retry, then fallback
                last_error = exc
                print(
                    f"[{model_name}] ServerError (attempt {attempt + 1}/2): {exc}"
                )
                if attempt == 0:
                    time.sleep(2)
            except errors.ClientError as exc:
                # 404 (model missing/unavailable) or 429 (rate limit) -> skip to next model immediately
                last_error = exc
                if getattr(exc, "code", None) in (404, 429):
                    print(
                        f"[{model_name}] Unavailable or rate-limited ({exc.code}). Switching model..."
                    )
                    break
                raise  # Re-raise real config errors like 400 / 401

    print(f"All Gemini fallback models failed. Last error: {last_error}")
    return (
        "Signal: NO_TRADE\n"
        f"Note: All Gemini models were temporarily unavailable ({last_error})."
    )


def generate_5m_chart(df: pd.DataFrame, last_n: int = 60) -> io.BytesIO:
    """Renders the last N M5 candles with EMA 9, EMA 21, and VWAP in IST."""
    plot_df = df.tail(last_n).copy()
    plot_df.index = plot_df.index.tz_convert(IST)

    addplots = [
        mpf.make_addplot(plot_df["EMA9"], color="cyan", width=1.2),
        mpf.make_addplot(plot_df["EMA21"], color="orange", width=1.2),
        mpf.make_addplot(plot_df["VWAP"], color="purple", width=1.1, linestyle="--"),
    ]

    buf = io.BytesIO()
    mpf.plot(
        plot_df,
        type="candle",
        style="charles",
        addplot=addplots,
        volume=False,
        title=f"XAU/USD (OANDA) - 5m (Last {len(plot_df)} Bars, IST)",
        ylabel="Price (USD)",
        savefig=dict(fname=buf, dpi=150, bbox_inches="tight"),
    )
    buf.seek(0)
    return buf


def send_telegram_alert(caption: str, image_buf: io.BytesIO) -> None:
    """Sends the 5m chart image and signal caption to Telegram."""
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    files = {"photo": ("xauusd_5m.png", image_buf, "image/png")}
    # Telegram photo captions cap at 1024 chars; fall back to plain text if exceeded
    safe_caption = caption[:1024]
    data = {
        "chat_id": TELEGRAM_CHAT_ID,
        "caption": safe_caption,
    }
    resp = requests.post(url, data=data, files=files, timeout=20)
    print("Telegram status:", resp.status_code)
    resp.raise_for_status()


def main():
    now_utc = datetime.now(timezone.utc)
    if is_weekend_closed(now_utc):
        print("Market closed for weekend. Skipping.")
        return

    df = fetch_and_update_csv()
    if df.empty or len(df) < 25:
        print("Insufficient candle data. Skipping.")
        return

    last_candle_age = now_utc - df.index.max().to_pydatetime()
    if last_candle_age > pd.Timedelta(minutes=25):
        print(f"Stale feed ({last_candle_age}). Likely market holiday or maintenance. Skipping.")
        return

    df = compute_indicators(df)
    quotes = fetch_live_quotes()
    snap = build_snapshot(df, quotes)
    prompt = DYNAMIC_5M_GOLD_PROMPT_TEMPLATE.format(**snap)
    llm_analysis = evaluate_signal_with_gemini(prompt)

    spread_part = f" | Spread: {snap['spread_str']}" if quotes else ""
    header = (
        f"XAU/USD 5m (OANDA) | {snap['timestamp_ist']}\n"
        f"Close: {snap['close_px']:.3f}{spread_part} | ATR(14): {snap['atr14']:.2f} | RSI(14): {snap['rsi14']:.1f}\n\n"
    )
    caption = header + llm_analysis

    chart_buf = generate_5m_chart(df, last_n=60)
    send_telegram_alert(caption, chart_buf)
    print("Alert and XAU/USD 5m chart sent.")


if __name__ == "__main__":
    main()
