from datetime import datetime, timedelta, timezone
from io import BytesIO
import os
import mplfinance as mpf
import pandas as pd
import requests


def fetch_past_week_xauusd_5m() -> pd.DataFrame:
    api_key = os.environ["OANDA_API_KEY"]
    raw_base = os.environ.get("OANDA_BASE_URL", "").strip()
    base_url = (
        raw_base.rstrip("/")
        if raw_base.startswith(("https://", "http://"))
        else "https://api-fxpractice.oanda.com"
    )
    url = f"{base_url}/v3/instruments/XAU_USD/candles"

    from_dt = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
    to_dt = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    headers = {"Authorization": f"Bearer {api_key}"}
    params = {
        "granularity": "M5",
        "price": "M",
        "from": from_dt,
        "to": to_dt,
    }

    resp = requests.get(url, headers=headers, params=params, timeout=30)
    resp.raise_for_status()
    candles = resp.json().get("candles", [])

    rows = []
    for c in candles:
        if not c.get("complete", True):
            continue
        mid = c["mid"]
        rows.append({
            "Date": pd.to_datetime(c["time"]),
            "Open": float(mid["o"]),
            "High": float(mid["h"]),
            "Low": float(mid["l"]),
            "Close": float(mid["c"]),
            "Volume": int(c.get("volume", 0)),
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index("Date").sort_index()
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()
    return df


def render_chart_bytes(df: pd.DataFrame, last_n: int = 240) -> BytesIO:
    plot_df = df.tail(last_n)
    addplots = [
        mpf.make_addplot(plot_df["EMA9"], color="cyan", width=1.1),
        mpf.make_addplot(plot_df["EMA21"], color="orange", width=1.1),
    ]
    buf = BytesIO()
    mpf.plot(
        plot_df,
        type="candle",
        style="charles",
        addplot=addplots,
        title=f"XAU/USD 5m Sample (Last {len(plot_df)} of {len(df)} Weekly Candles)",
        ylabel="Price (USD)",
        volume=False,
        savefig=dict(fname=buf, format="png", bbox_inches="tight"),
    )
    buf.seek(0)
    return buf


def send_telegram_photo(buf: BytesIO, caption: str) -> None:
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    resp = requests.post(
        url,
        data={"chat_id": chat_id, "caption": caption},
        files={"photo": ("xauusd_week_preview.png", buf, "image/png")},
        timeout=30,
    )
    print("Telegram response:", resp.status_code, resp.text)
    resp.raise_for_status()


if __name__ == "__main__":
    week_df = fetch_past_week_xauusd_5m()
    print(f"Fetched {len(week_df)} completed M5 candles over the past 7 days.")
    if not week_df.empty:
        img_buf = render_chart_bytes(week_df, last_n=240)
        latest = week_df.iloc[-1]
        caption = (
            f"XAU/USD 5m Past-Week Sample\n"
            f"Latest Close: {latest['Close']:.2f}\n"
            f"Week High / Low: {week_df['High'].max():.2f} / {week_df['Low'].min():.2f}\n"
            f"Candles Fetched (7d): {len(week_df)}"
        )
        send_telegram_photo(img_buf, caption)
