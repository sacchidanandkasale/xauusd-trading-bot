import io
import os
from datetime import datetime, timezone
import mplfinance as mpf
import pandas as pd
import requests

# Configuration (loaded from GitHub Secrets)
INSTRUMENT = "XAU_USD"
GRANULARITY = "M5"
CSV_FILE = "xauusd_24h_5m.csv"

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


def is_weekend_closed(now_utc: datetime) -> bool:
    """Spot XAU/USD trades Sun 22:00/23:00 UTC to Fri 22:00 UTC (varies with US DST)."""
    wd = now_utc.weekday()  # Mon=0 ... Sun=6
    if wd == 5:  # Saturday: closed all day
        return True
    if wd == 4 and now_utc.hour >= 22:  # Friday after 22:00 UTC
        return True
    if wd == 6 and now_utc.hour < 22:  # Sunday before 22:00 UTC
        return True
    return False


def fetch_and_update_csv() -> pd.DataFrame:
    """Fetches completed M5 XAU_USD candles from OANDA v20 and rolls the 24h CSV."""
    url = f"{OANDA_BASE_URL}/v3/instruments/{INSTRUMENT}/candles"
    headers = {"Authorization": f"Bearer {OANDA_API_KEY}"}
    params = {
        "granularity": GRANULARITY,
        "count": 300,  # ~25 hours of 5m candles
        "price": "M",  # Midpoint candles (use "B" for Bid or "A" for Ask)
    }

    resp = requests.get(url, headers=headers, params=params, timeout=15)
    resp.raise_for_status()
    candles = resp.json().get("candles", [])

    rows = []
    for c in candles:
        if not c.get("complete", False):
            continue  # Skip the currently forming candle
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

    # Retain rolling 24-hour window (up to 288 M5 bars)
    cutoff = df.index.max() - pd.Timedelta(hours=24)
    df = df[df.index >= cutoff]
    df.to_csv(CSV_FILE)
    return df


def fetch_live_spread() -> float | None:
    """Returns current XAU_USD ask - bid spread from OANDA pricing, or None."""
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
        best_bid = float(bids[0]["price"])
        best_ask = float(asks[0]["price"])
        return round(best_ask - best_bid, 3)
    except requests.RequestException as exc:
        print(f"Live spread lookup skipped ({exc})")
        return None


def generate_5m_chart(df: pd.DataFrame, last_n: int = 20) -> io.BytesIO:
    """Computes EMAs on full data and renders the last N M5 candles into a PNG buffer."""
    work_df = df.copy()
    work_df["EMA9"] = work_df["Close"].ewm(span=9, adjust=False).mean()
    work_df["EMA21"] = work_df["Close"].ewm(span=21, adjust=False).mean()

    plot_df = work_df.tail(last_n).copy()
    plot_df.index = plot_df.index.tz_convert("Asia/Kolkata")  # IST axis labels

    addplots = [
        mpf.make_addplot(plot_df["EMA9"], color="cyan", width=1.2),
        mpf.make_addplot(plot_df["EMA21"], color="orange", width=1.2),
    ]

    buf = io.BytesIO()
    mpf.plot(
        plot_df,
        type="candle",
        style="charles",
        addplot=addplots,
        volume=False,
        title=f"XAU/USD (OANDA) - 5m Chart (Last {len(plot_df)} Candles, EMA 9/21)",
        ylabel="Price (USD)",
        savefig=dict(fname=buf, dpi=150, bbox_inches="tight"),
    )
    buf.seek(0)
    return buf


def send_telegram_alert(caption: str, image_buf: io.BytesIO) -> None:
    """Sends the 5m chart image and signal caption to Telegram."""
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    files = {"photo": ("xauusd_5m.png", image_buf, "image/png")}
    data = {
        "chat_id": TELEGRAM_CHAT_ID,
        "caption": caption,
        "parse_mode": "Markdown",
    }
    resp = requests.post(url, data=data, files=files, timeout=15)
    print("Telegram status:", resp.status_code)
    resp.raise_for_status()


def main():
    now_utc = datetime.now(timezone.utc)
    if is_weekend_closed(now_utc):
        print("Market closed for weekend. Skipping.")
        return

    df = fetch_and_update_csv()
    if df.empty or len(df) < 21:
        print("Insufficient candle data. Skipping.")
        return

    # Holiday / stale data guard: skip if latest closed candle is older than 25 minutes
    last_candle_age = now_utc - df.index.max().to_pydatetime()
    if last_candle_age > pd.Timedelta(minutes=25):
        print(f"Stale feed ({last_candle_age}). Likely market holiday or maintenance. Skipping.")
        return

    # EMA 9 / 21 calculation on full available history
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()
    latest = df.iloc[-1]

    trend = "BULLISH" if latest["EMA9"] > latest["EMA21"] else "BEARISH"
    spread = fetch_live_spread()
    spread_line = f"\n• Spread: `${spread:.2f}`" if spread is not None else ""

    caption = (
        f"*XAU/USD 5m Update (OANDA)*\n"
        f"• Price: `${latest['Close']:.2f}`{spread_line}\n"
        f"• 24h High / Low: `${df['High'].max():.2f}` / `${df['Low'].min():.2f}`\n"
        f"• Signal (EMA 9/21): *{trend}*"
    )

    chart_buf = generate_5m_chart(df, last_n=20)
    send_telegram_alert(caption, chart_buf)
    print("Alert and XAU/USD 5m chart sent.")


if __name__ == "__main__":
    main()
