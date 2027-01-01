import ssl
import certifi
from py5paisa import FivePaisaClient
from py5paisa.order import Order, OrderType, Exchange
import pyotp
import os
import mibian as mb
working_dir = os.path.dirname(os.path.abspath(__file__))
import pandas as pd
import datetime as dt
import auth
import pandas_ta as ta
import numpy as np
import requests
import Telegram_token
import math
from openpyxl import load_workbook
import json
import threading
import pytz
import joblib
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
UTC = pytz.timezone('Asia/Kolkata')
import time
from pymongo import MongoClient
import sklearn
import requests

from collections import deque, Counter

try:
    import pandas_ta as ta
except ImportError as e:
    raise ImportError(
        "pandas_ta is required for the multi-indicator divergence engine "
        "(pip install pandas_ta)"
    ) from e

try:
    from scipy.signal import argrelextrema
except ImportError as e:
    raise ImportError(
        "scipy is required for the standalone find_swing_levels() utility "
        "(pip install scipy)"
    ) from e


ssl_context = ssl.create_default_context(cafile=certifi.where())

print("scikit-learn version:", sklearn.__version__)
#uri = "mongodb+srv://singhrajeev1470_db_user:kaPh8sxuaVFWWsSr@cluster0.mtmtbrr.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0&tls=true"

# Connect to MongoDB
#client1 = MongoClient(uri, tls=True, tlsCAFile=certifi.where())

# Choose a database (it will be created if not exist)
#db = client1['AlgoTradingDB']
#print(db.list_collection_names())
#ce_collection = db["CE_Options"]
#pe_collection = db["PE_Options"]

client = FivePaisaClient(cred=auth.cred)
print(pyotp.TOTP(auth.token).now())

# New TOTP based authentication
client.get_totp_session(auth.client_id, pyotp.TOTP(auth.token).now(), auth.pin)

# User Inputs
START_TIME = [9, 16, 0]  # Algo Start Time
EXIT_TIME = [23, 30, 0]  # Algo End Time

Total_Cash = 10000
Max_Position = 1
Total_Cash_per_position = int(Total_Cash / Max_Position)

Take_Profit = 20

#Tickers = ['NIFTY 08 MAY 2025 CE 24400.00','NIFTY 08 MAY 2025 PE 24400.00']


import json
import os

ticker_path = os.path.join(os.path.dirname(__file__), "tickers.json")
print("🔍 Looking for:", ticker_path)

if os.path.exists(ticker_path):
    print("📂 Loading tickers.json...")
    with open(ticker_path, "r") as f:
        Tickers = json.load(f)


# Getting Instrument
instrument_df = pd.read_csv('ScripMasterfno.csv')
instrument_df = instrument_df[(instrument_df.Exch == 'N')]
#print(instrument_df[(instrument_df.Name == 'NIFTY 03 APR 2025 CE 23300.00')])








signal_data = []

# Getting Script Code
def scripcode_lookup(instrument=instrument_df, symbol='TCS'):
    ## This function is used to find the instrument token number
    try:
        return instrument[instrument.Name == symbol].ScripCode.values[0]
    except:
        return -1



def get_cash_market_data_3(timeframe='3m'):
    df = pd.DataFrame(client.historical_data(Exch='N', ExchangeSegment='C', ScripCode=999920000, time=timeframe,
                                             From=dt.date.today() - dt.timedelta(5), To=dt.date.today()))

    print(df.columns)
    df.set_index("Datetime", inplace=True)
    print(df)
    return df



def get_cash_market_data(symbol, timeframe):
    scriptcode = scripcode_lookup(instrument_df, symbol)
    sym=symbol

    parts = symbol.split()
    ticker = parts[0]  # Extract ticker
    expiry = f"{parts[1]} {parts[2]} {parts[3]}"  # Extract expiry date
    opttype = parts[4]  # Extract option type (CE/PE)
    strike = float(parts[5])  # Extract strike price and convert to float

    df = pd.DataFrame(client.historical_data(Exch='N', ExchangeSegment='D', ScripCode=scriptcode, time=timeframe,
                                             From=dt.date.today()-dt.timedelta(3), To=dt.date.today()))

    df.set_index("Datetime", inplace=True)
    df["Option_Type"] = opttype
    df["Strike_Price"] = strike
    



    print(df)
    return df







def opt_exp(ticker):
    # Filter the relevant data for the given ticker and options
    dates = instrument_df[
        (instrument_df.SymbolRoot == ticker) & ((instrument_df.ScripType == 'CE') | (instrument_df.ScripType == 'PE'))]

    # Get the unique expiry dates and convert them to datetime objects
    dates = dates['Expiry'].unique().tolist()

    dates = [dt.datetime.strptime(date, '%Y-%m-%d') for date in dates]

    # Get today's date
    today = dt.datetime.today()

    # Sort the dates in ascending order
    dates.sort()

    # Find the next available date after today (skip today's date)
    future_dates = [date for date in dates if date > today]

    if future_dates:
        # Get the next available future date
        trade = future_dates[0]
    else:
        # If no future date is found, return None or handle the fallback
        return "No future expiry dates available."

    # Return the selected expiry date in the desired format
    return trade.strftime('%d %b %Y')



def process_expiry_date(date_str):
    # Extract the timestamp from the '/Date(...)' format
    timestamp = int(date_str.split('(')[1].split('+')[0])

    # Convert the timestamp to a datetime object
    date = dt.datetime.utcfromtimestamp(timestamp / 1000.0)

    # Convert datetime to the required format
    formatted_date = date.strftime('%d %b %Y')

    return timestamp, formatted_date


DELTA = 30

def fetch_option_data(option_string):
    print(option_string)
    expiry1 = opt_exp("NIFTY")
    print(expiry1)
    parts = option_string.split()
    ticker = parts[0]  # Extract ticker
    expiry = f"{parts[1]} {parts[2]} {parts[3]}"  # Extract expiry date
    opttype = parts[4]  # Extract option type (CE/PE)
    strike = float(parts[5])  # Extract strike price and convert to float

    target_strike = int(strike)  # Convert strike price to integer

    a = client.get_expiry("N", ticker)
    expiry_list = pd.DataFrame(a['Expiry'])
    spot_price = a['lastrate'][0]['LTP']

    # Process expiry dates
    expiry_list['Timestamp'], expiry_list['Format'] = zip(*expiry_list['ExpiryDate'].apply(process_expiry_date))

    # Get timestamp for target expiry
    timestamp_row = expiry_list[expiry_list.Format == expiry1]
    if timestamp_row.empty:
        print("Error: Expiry date not found")
        return None
    timestamp = timestamp_row.Timestamp.values[0]

    # Fetch option chain for the expiry
    option_chain = client.get_option_chain("N", ticker, timestamp)
    option_chain = pd.DataFrame(option_chain['Options'])

    # Filter for specified option type (CE or PE) & non-zero last traded price
    option_chain = option_chain[(option_chain.CPType == opttype) & (option_chain.LastRate != 0)]

    # Filter only for the target strike price
    option_chain = option_chain[option_chain.StrikeRate == target_strike]

    if option_chain.empty:
        print("Error: No data for target strike price")
        return None

    option_chain['SPOT'] = spot_price
    startTime = dt.datetime.today()
    date_obj = dt.datetime.strptime(expiry, "%d %b %Y")
    daysToExpiry = max((date_obj-startTime).days, 1)  # Ensure non-negative days

    # Create DataFrame
    opt_data = pd.DataFrame()
    opt_data['SPOT'] = option_chain['SPOT']
    opt_data['STRIKE'] = option_chain['StrikeRate']
    opt_data[f'{opttype}_LTP'] = option_chain['LastRate']
    opt_data['OI'] = option_chain['OpenInterest']
    opt_data['SYMBOL'] = option_chain['Name']
    opt_data = opt_data.reset_index(drop=True)

    Delta, Gamma, Theta, IV = [], [], [], []

    # Calculate Implied Volatility, Delta, Gamma, Theta
    r = 10  # Risk-free rate
    for i in range(len(opt_data)):
        c = mb.BS([opt_data['SPOT'][i], opt_data['STRIKE'][i], r, daysToExpiry],
                  callPrice=opt_data[f'{opttype}_LTP'][i])
        civ = c.impliedVolatility  # Fetch implied volatility
        cg = mb.BS([opt_data['SPOT'][i], opt_data['STRIKE'][i], r, daysToExpiry], volatility=civ)

        if opttype == 'CE':
            Delta.append(cg.callDelta * 100)
            Theta.append(cg.callTheta)
        else:
            Delta.append(cg.putDelta * 100)
            Theta.append(cg.putTheta)

        Gamma.append(cg.gamma * 100)  # Convert to percentage
        IV.append(civ)  # Store IV

    # Storing calculated Greeks in DataFrame
    opt_data[f'{opttype}_Delta'] = Delta
    opt_data[f'{opttype}_Gamma'] = Gamma
    opt_data[f'{opttype}_Theta'] = Theta
    opt_data['Implied_Volatility'] = IV

    opt_data["inserted_at"] = dt.datetime.now(UTC).strftime("%d-%b-%Y %I:%M%p")
    records = opt_data.to_dict("records")

    # Save to Excel
    if opttype == 'CE':
        db['NIFTY_CE'].insert_many(opt_data.to_dict('records'))
    else:
        db['NIFTY_PE'].insert_many(opt_data.to_dict('records'))

    return opt_data



def volume_oscillator(df, fast=14, slow=28):
    ema_fast = df['Volume'].ewm(span=fast, adjust=False).mean()
    ema_slow = df['Volume'].ewm(span=slow, adjust=False).mean()
    vo = ((ema_fast - ema_slow) / ema_slow) * 100
    return vo


def detect_trendline_touches_for_strategy(df: pd.DataFrame,
                                          swing_period: int = 8,
                                          min_hl_points: int = 2,
                                          lookback_candles: int = 50,
                                          tolerance: float = 0.007,
                                          extend_back: bool = True):
    """
    Trendline touch detector that extends line BACKWARDS to find ALL touches

    Args:
        df: DataFrame with OHLC data
        swing_period: Candles to look left/right (8 = 24 minutes for 3m)
        min_hl_points: Minimum Higher Lows to connect (2-3)
        lookback_candles: Analyze last N candles (50 = 2.5 hours for 3m)
        tolerance: Touch tolerance (0.007 = 0.7%)
        extend_back: Extend trendline backwards to find earlier touches

    Returns:
        List of indices where touches occur
    """

    # Only analyze recent candles
    if len(df) > lookback_candles:
        start_idx = len(df)-lookback_candles
        df_recent = df.iloc[start_idx:].copy()
        offset = start_idx
    else:
        df_recent = df.copy()
        offset = 0

    # Find swing lows
    swing_lows = []
    for i in range(swing_period, len(df_recent)):
        # Allow recent candles without full right-side confirmation
        if i+swing_period > len(df_recent):
            current_low = df_recent['Low'].iloc[i]
            left_lows = df_recent['Low'].iloc[max(0, i-swing_period):i]

            if len(left_lows) > 0 and current_low <= left_lows.min():
                swing_lows.append((i+offset, current_low))
        else:
            current_low = df_recent['Low'].iloc[i]
            left_lows = df_recent['Low'].iloc[i-swing_period:i]
            right_lows = df_recent['Low'].iloc[i+1:min(len(df_recent), i+swing_period+1)]

            if current_low <= left_lows.min() and current_low <= right_lows.min():
                swing_lows.append((i+offset, current_low))

    if len(swing_lows) < 2:
        # print(f"⚠️ Only found {len(swing_lows)} swing lows. Need at least 2.")
        return []

    # print(f"✓ Found {len(swing_lows)} swing lows")

    # Filter for Higher Lows
    higher_lows = [swing_lows[0]]
    for i in range(1, len(swing_lows)):
        idx, low = swing_lows[i]
        prev_idx, prev_low = higher_lows[-1]

        # Accept if higher or nearly equal (0.2% tolerance)
        if low >= prev_low * 0.998:
            higher_lows.append((idx, low))

    if len(higher_lows) < min_hl_points:
        # print(f"⚠️ Only found {len(higher_lows)} Higher Lows. Need at least {min_hl_points}.")
        return []

    # print(f"✓ Found {len(higher_lows)} Higher Lows")
    # print(f"   Points: {[(idx, round(price, 2)) for idx, price in higher_lows]}")

    # Take most recent Higher Lows for trendline
    recent_hl = higher_lows[-min_hl_points:]
    idx1, price1 = recent_hl[0]
    idx2, price2 = recent_hl[-1]

    # Calculate trendline
    slope = (price2-price1) / (idx2-idx1)

    # Accept flat or upward lines
    if slope < -0.0001:
        # print(f"⚠️ Negative slope: {slope:.6f}. Not an uptrend.")
        return []

    intercept = price1-slope * idx1


    print(f"✓ Trendline: slope={slope:.6f}, intercept={intercept:.2f}")
    print(f"   Line connects indices {idx1} to {idx2}")

    # Extend trendline backwards
    if extend_back:
        search_start = max(0, len(df)-lookback_candles)
        # print(f"   Extending line backwards from index {idx1} to index {search_start}")
    else:
        search_start = idx1

    # Detect touches from the START of lookback period to END of data
    touch_indices = []

    for i in range(search_start, len(df)):
        line_value = slope * i+intercept
        threshold = line_value * tolerance

        current_low = df['Low'].iloc[i]
        current_high = df['High'].iloc[i]
        current_close = df['Close'].iloc[i]

        # Skip anchor points
        is_anchor_point = any(i == hl_idx for hl_idx, _ in recent_hl)

        if i > 0 and not is_anchor_point:
            prev_close = df['Close'].iloc[i-1]

            # Detection methods
            touch_from_above = (prev_close > line_value and
                                current_low <= line_value+threshold)

            crosses_line = (current_low <= line_value+threshold and
                            current_high >= line_value-threshold)

            close_near_line = abs(current_close-line_value) <= threshold

            low_touches = abs(current_low-line_value) <= threshold

            # Detect touch
            if touch_from_above or crosses_line or close_near_line or low_touches:
                # Additional validation: don't add if price breaks significantly below
                if current_close > line_value-(threshold * 2):
                    touch_indices.append(i)
                    # touch_type = 'from_above' if touch_from_above else ('cross' if crosses_line else ('close' if close_near_line else 'low_bounce'))

                    # Only print recent touches to avoid spam
                    # if i >= len(df) - 20:
                    #     print(f"   Touch at index {i}: Low={current_low:.2f}, Close={current_close:.2f}, Line={line_value:.2f} ({touch_type})")

    # print(f"✓ Found {len(touch_indices)} total touches (from index {search_start} to {len(df)-1})")

    # Show distribution of touches
    # if len(touch_indices) > 0:
    #     print(f"   First touch at index: {touch_indices[0]}")
    #     print(f"   Last touch at index: {touch_indices[-1]}")
    #     print(f"   Touch indices: {touch_indices}")

    return touch_indices










GROQ_API_KEY = os.getenv("GROQ_API_KEY")










def fetch_ohlcv(symbol, timeframe="3m", candles=30, existing_data=None):
    """
    Fetch OHLCV data for LLM analysis.
    If existing_data is provided, use it directly.
    Otherwise fetch from 5paisa API.
    """
    print('📡 fetch_ohlcv called')

    # ═══════════════════════════════════════════════════════════════
    #  PATH 1: Use existing data (same data super_trend analyzed)
    # ═══════════════════════════════════════════════════════════════
    if existing_data is not None and isinstance(existing_data, pd.DataFrame):
        print('  ✅ Using existing DataFrame (same as super_trend input)')

        required = {"Open", "High", "Low", "Close", "Volume"}
        if not required.issubset(existing_data.columns):
            print(f"  ❌ Missing columns: {required - set(existing_data.columns)}")
            return None

        df = existing_data.tail(candles).copy()

        ohlcv = []
        for _, r in df.iterrows():
            try:
                ohlcv.append({
                    "o": round(float(r["Open"]), 2),
                    "h": round(float(r["High"]), 2),
                    "l": round(float(r["Low"]), 2),
                    "c": round(float(r["Close"]), 2),
                    "v": int(float(r["Volume"]))
                })
            except (ValueError, TypeError) as e:
                print(f"  ⚠️ Skipping bad row: {e}")
                continue

        if len(ohlcv) == 0:
            print("  ❌ No valid OHLCV rows")
            return None

        print(f"  📊 Converted {len(ohlcv)} candles from existing data")
        return ohlcv

    # ═══════════════════════════════════════════════════════════════
    #  PATH 2: Fresh API fetch (fallback)
    # ═══════════════════════════════════════════════════════════════
    print('  📡 Fetching fresh from 5paisa API...')

    scripcode = scripcode_lookup(instrument_df, symbol)
    print(f'  ScripCode: {scripcode}')
    if not scripcode:
        print("  ❌ ScripCode not found")
        return None

    try:
        raw = client.historical_data(
            Exch='N', ExchangeSegment='D',
            ScripCode=scripcode,
            time=timeframe,
            From=dt.date.today() - dt.timedelta(5),
            To=dt.date.today()
        )
    except Exception as e:
        print(f"  ❌ API call failed: {e}")
        return None

    # ═══════════════════════════════════════════════════════════════
    #  🔥 FIX: Handle both DataFrame and list/dict returns
    # ═══════════════════════════════════════════════════════════════
    if isinstance(raw, pd.DataFrame):
        df = raw.copy()
    elif isinstance(raw, list):
        if len(raw) == 0:
            print("  ❌ API returned empty list")
            return None
        df = pd.DataFrame(raw)
    elif isinstance(raw, dict):
        df = pd.DataFrame([raw])
    else:
        print(f"  ❌ Unexpected API return type: {type(raw)}")
        return None

    # Check if DataFrame is empty
    if df.empty:
        print("  ❌ API returned empty DataFrame")
        return None

    print(f"  📦 API returned {len(df)} rows")
    print(f"  📋 Columns: {list(df.columns)}")

    # ─── Datetime handling ───
    datetime_col = None
    for col in ["Datetime", "DateTime", "Date", "Time", "datetime", "date"]:
        if col in df.columns:
            datetime_col = col
            break

    if datetime_col:
        try:
            df[datetime_col] = pd.to_datetime(df[datetime_col])
            df = df.sort_values(datetime_col)
        except Exception as e:
            print(f"  ⚠️ DateTime parse warning: {e}")

    # ─── Column normalization ───
    col_map = {}
    for col in df.columns:
        cl = col.lower().strip()
        if cl in ('open', 'o'):
            col_map[col] = 'Open'
        elif cl in ('high', 'h'):
            col_map[col] = 'High'
        elif cl in ('low', 'l'):
            col_map[col] = 'Low'
        elif cl in ('close', 'c'):
            col_map[col] = 'Close'
        elif cl in ('volume', 'v', 'vol'):
            col_map[col] = 'Volume'

    if col_map:
        df = df.rename(columns=col_map)

    # ─── Validate columns ───
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        print(f"  ❌ Missing columns: {missing}")
        print(f"  Available: {list(df.columns)}")
        return None

    # ─── Drop extra columns, keep only OHLCV ───
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df = df.tail(candles)

    # ─── Convert to list of dicts ───
    ohlcv = []
    for _, r in df.iterrows():
        try:
            ohlcv.append({
                "o": round(float(r["Open"]), 2),
                "h": round(float(r["High"]), 2),
                "l": round(float(r["Low"]), 2),
                "c": round(float(r["Close"]), 2),
                "v": int(float(r["Volume"]))
            })
        except (ValueError, TypeError) as e:
            print(f"  ⚠️ Skipping bad row: {e}")
            continue

    if len(ohlcv) == 0:
        print("  ❌ No valid OHLCV rows")
        return None

    print(f"  ✅ Returning {len(ohlcv)} candles")
    return ohlcv





def llm_trade_signal(symbol, ohlcv, timeframe, signal_context=None):
    """
    ADVANCED LLM FILTER — REJECT BAD TRADES ONLY

    Role:
    - DO NOT generate signals
    - DO NOT overthink indicators
    - ONLY detect traps & risky setups

    Output:
    - "buy" → allow trade
    - "no trade" → reject trade
    """

    print('🧠 llm_trade_signal (ADVANCED FILTER MODE)')

    if not ohlcv or len(ohlcv) < 12:
        return _no_trade_response("Not enough candles")

    closes  = [c["c"] for c in ohlcv]
    highs   = [c["h"] for c in ohlcv]
    lows    = [c["l"] for c in ohlcv]
    opens   = [c["o"] for c in ohlcv]
    volumes = [c["v"] for c in ohlcv]

    current_price = closes[-1]

    # ─────────────────────────────────────────────
    # 🔹 Compact Structured Context (IMPORTANT)
    # ─────────────────────────────────────────────
    last_6 = [
        {
            "o": round(opens[i],2),
            "h": round(highs[i],2),
            "l": round(lows[i],2),
            "c": round(closes[i],2)
        }
        for i in range(-6, 0)
    ]

    avg_vol_5 = sum(volumes[-5:]) / 5
    vol_ratio = round(volumes[-1] / avg_vol_5, 2) if avg_vol_5 > 0 else 1

    recent_high = max(highs[-10:])
    recent_low  = min(lows[-10:])
    range_pos = round((current_price - recent_low) / (recent_high - recent_low), 2) if recent_high != recent_low else 0.5

    primary_reason = signal_context.get("reason","") if signal_context else ""

    # ─────────────────────────────────────────────
    # 🔥 ADVANCED PROMPT (THIS IS THE EDGE)
    # ─────────────────────────────────────────────
    prompt = f"""
You are an ELITE OPTIONS SCALPING RISK MANAGER.

You DO NOT give buy signals.
You ONLY REJECT bad trades.

Analyze the structure deeply like a professional trader.

DATA:
Candles (last 6):
{last_6}

Volume ratio (current / avg5): {vol_ratio}
Range position (0=low, 1=high): {range_pos}
Recent High: {recent_high}
Recent Low: {recent_low}

Primary Signal Reason:
{primary_reason}

----------------------------------------

REJECT TRADE if you see ANY of these:

1. CHOPPY MARKET:
- overlapping candles
- no clear direction
- alternating colors

2. FAKE BREAKOUT:
- price near high but weak close
- upper wicks / rejection
- breakout without volume follow-through

3. EXHAUSTION MOVE:
- 2-3 strong candles already done
- late entry near top

4. LOW QUALITY MOMENTUM:
- small bodies
- inconsistent candle structure

5. BAD LOCATION:
- range_pos > 0.75 (too close to resistance)
- no room to move

----------------------------------------

ALLOW TRADE ONLY IF:
- clean directional candles
- strong closes near highs
- no rejection wicks
- not extended already

----------------------------------------

STRICT RULE:
When in doubt → REJECT TRADE

----------------------------------------

Return ONLY JSON:

{{
  "signal": "buy" or "no trade",
  "confidence": 0.0-1.0,
  "reason": "very short explanation"
}}
"""

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.3-70b-versatile",
                "temperature": 0.0,   # ❗ ultra deterministic
                "max_tokens": 120,
                "messages": [
                    {"role": "system", "content": (
                        "You are a strict risk manager. "
                        "You reject bad trades aggressively. "
                        "You NEVER hallucinate. "
                        "Output ONLY valid JSON."
                    )},
                    {"role": "user", "content": prompt}
                ]
            },
            timeout=10
        )

        if response.status_code != 200:
            return _no_trade_response(f"API error {response.status_code}")

        content = response.json()["choices"][0]["message"]["content"].strip()

        if "```" in content:
            content = content.replace("```json","").replace("```","")

        result = json.loads(content[content.index("{"):content.rindex("}")+1])

        signal = str(result.get("signal","no trade")).lower()
        confidence = float(result.get("confidence",0.0))

        if signal not in ("buy","no trade"):
            signal = "no trade"

        # ─────────────────────────────────────────────
        # 🔒 FINAL SAFETY (VERY IMPORTANT)
        # ─────────────────────────────────────────────
        if confidence < 0.55:
            signal = "no trade"

        entry = current_price
        stop_loss = round(current_price - 10, 2)
        target_1  = round(current_price + 20, 2)
        target_2  = round(current_price + 30, 2)

        final = {
            "signal": signal,
            "confidence": round(confidence,2),
            "entry": entry,
            "stop_loss": stop_loss,
            "target_1": target_1,
            "target_2": target_2,
            "reason": result.get("reason","")
        }

        print(f"  🧠 FILTER RESULT: {signal} | {confidence} | {final['reason']}")
        return final

    except Exception as e:
        return _no_trade_response(f"LLM error: {e}")





# ===========================================================================
# INDICATOR WEIGHT CONFIG  (base reliability score, tunable)
# ===========================================================================
INDICATOR_WEIGHTS = {
    "MFI":    0.95,   # volume + price, strong divergence signal
    "OBV":    0.90,   # cumulative volume, trend confirmation
    "VWMACD": 0.88,   # volume-weighted momentum, high quality
    "MACD":   0.80,   # classic, well-tested
    "Hist":   0.72,   # MACD histogram, slightly noisier
    "RSI":    0.78,   # reliable but can stay extreme long
    "CCI":    0.70,   # decent, more prone to whipsaws
    "CMF":    0.68,   # volume flow, medium reliability
    "Stoch":  0.60,   # fast, noisy
    "MOM":    0.58,   # raw momentum, noisiest
}

REGULAR_DIV_MULTIPLIER = 1.10   # regular divergence slightly more reliable
HIDDEN_DIV_MULTIPLIER  = 0.95   # hidden divergence slightly more speculative


def compute_indicator_extreme_bonus(name: str, value: float) -> float:
    """
    Returns a bonus multiplier [0.85 – 1.25] based on how extreme
    the indicator reading is at the divergence bar.
    More extreme = stronger divergence confirmation.
    """
    if np.isnan(value):
        return 1.0

    if name == "RSI":
        # RSI < 30 is oversold; deeper = stronger
        if value <= 20:   return 1.25
        if value <= 25:   return 1.15
        if value <= 30:   return 1.05
        if value <= 40:   return 1.00
        return 0.90  # RSI divergence above 40 is weak

    if name == "Stoch":
        if value <= 10:   return 1.20
        if value <= 20:   return 1.10
        if value <= 30:   return 1.00
        return 0.88

    if name == "MFI":
        if value <= 15:   return 1.25
        if value <= 20:   return 1.15
        if value <= 30:   return 1.05
        if value <= 40:   return 1.00
        return 0.90

    if name == "CCI":
        # CCI < -100 is oversold territory
        if value <= -200: return 1.25
        if value <= -150: return 1.15
        if value <= -100: return 1.05
        if value <= -50:  return 1.00
        return 0.90

    if name in ("MACD", "Hist", "VWMACD"):
        # Negative value means bearish momentum -> good for bullish divergence
        if value < 0:     return 1.10
        return 0.95

    if name == "CMF":
        if value <= -0.2: return 1.15
        if value < 0:     return 1.05
        return 0.95

    if name == "MOM":
        if value < 0:     return 1.05
        return 0.95

    if name == "OBV":
        # OBV doesn't have a natural oversold level; neutral bonus
        return 1.0

    return 1.0


def compute_slope_bonus(slope_ratio: float) -> float:
    """
    slope_ratio = abs(indicator_slope / price_slope)
    A larger ratio means the indicator diverges MORE sharply from price,
    which is a stronger signal.
    Returns a multiplier in [0.90 – 1.20].
    """
    if np.isnan(slope_ratio) or slope_ratio <= 0:
        return 1.0
    if slope_ratio >= 3.0:  return 1.20
    if slope_ratio >= 2.0:  return 1.15
    if slope_ratio >= 1.5:  return 1.10
    if slope_ratio >= 1.0:  return 1.05
    if slope_ratio >= 0.5:  return 1.00
    return 0.90


def score_to_label(score: float) -> str:
    """Human-readable strength label from 0-100 score."""
    if score >= 80: return "VERY STRONG 🔥🔥🔥"
    if score >= 65: return "STRONG 🔥🔥"
    if score >= 50: return "MODERATE 🔥"
    if score >= 35: return "WEAK ⚠️"
    return "VERY WEAK ❄️"


import numpy as np
import pandas as pd


def _detect_option_type(symbol, df=None):
    """Detect 'CE' or 'PE' from symbol string (e.g. 'NIFTY 05 JAN 2027 PE 25300', 'NIFTY25200CE')."""
    s = str(symbol).upper()
    if re.search(r"(?:^|[\s_\-\d])CE(?:$|[\s_\-\d])", s) or s.endswith("CE"):
        return "CE"
    if re.search(r"(?:^|[\s_\-\d])PE(?:$|[\s_\-\d])", s) or s.endswith("PE"):
        return "PE"
    if df is not None and "Option_Type" in df.columns and len(df):
        ot = str(df["Option_Type"].iloc[0]).upper().strip()
        if ot in ("CE", "PE"):
            return ot
    return None


def super_trend(
    symbol, data, pivot_period=8, min_count=1, maxpp=10, maxbars=200,
    search="Regular/Hidden", showlast=False, dontconfirm=False, source="Close",
    start_time=dt.time(9, 0), stoch_oversold=50.0, stoch_lookback=1,
    min_pivot_atr_mult=0.0, cooldown_candles=1, verbose=True,
    use_order_block_confluence=True, require_ob_confluence=False,
    ob_min_displacement_atr=1.2, ob_max_age_bars=150,
    ob_zone_buffer_atr_mult=0.05, ob_lookback_bars=None,
    end_time=None, lookback_days=None, one_signal_per_pivot=True,
    closed_candle_only=True, candle_minutes=3, as_of=None,
    entry_mode="selective", cmf_level=-0.15, cmf_rise_bars=2,
    cmf_valid_bars=5, cvi_min=-30.0, cvi_max=15.0, cvi_length=10,
    stoch_level=20.0, stoch_cmf_rise_bars=1, stoch_arm_bars=6,
    stop_atr=1.5, target_atr=2.5, max_bars=10,
    last_entry=dt.time(15, 0), square_off=dt.time(15, 15),
    avoid_midday=True, midday_start=dt.time(11, 30), midday_end=dt.time(13, 30),
    ce_min_body_pct=0.50, ce_cci_dip=-100.0, ce_cci_lookback=5,
    pe_max_rsi=55.0, ema_slow=15,
):
    """
    entry_mode="selective" (default): symbol-aware CE/PE rules (no midday chop).
      - BUY CE (detected from symbol):
          Mandatory: strong bullish candle (body > ce_min_body_pct of range),
          CMF rising, outside midday (11:30-13:30) and <= last_entry.
          Trigger (either):
            1. OB Continuation: active bullish OB + Close > prev High + DeltaMACD rising.
            2. Deep CCI Reversal: CCI(10) < -100 in prior 5 bars + CCI crosses above 0.
          Exit: SL = entry - stop_atr*ATR, Target = entry + target_atr*ATR,
                time exit after max_bars, square off at square_off.
      - BUY PE (detected from symbol):
          Mandatory: outside midday (11:30-13:30) and <= last_entry.
          Trigger (all):
            1. ARM: slow %K and %D both < stoch_level within prior stoch_arm_bars (6).
            2. CROSS: %K crosses stoch_level from below to above.
            3. CMF rising and RSI(14) < pe_max_rsi (55).
          Exit: SL = entry - stop_atr*ATR, no fixed target; after a close above
                EMA(ema_slow), exit on first closed candle below EMA(ema_slow),
                square off at square_off.
    Also supports entry_mode="stoch", "cmf", and "divergence".
    Row i uses only rows <= i (except showlast=True). Timestamps are IST candle-open times.
    """
    regular, hidden = "regular" in search.lower(), "hidden" in search.lower()
    if not (regular or hidden):
        raise ValueError("search must be 'Regular', 'Hidden' or 'Regular/Hidden'")
    if entry_mode not in ("selective", "stoch", "cmf", "divergence"):
        raise ValueError("entry_mode must be 'selective', 'stoch', 'cmf' or 'divergence'")
    if cvi_min is None:
        cvi_min = -np.inf
    if cvi_min >= cvi_max:
        raise ValueError("cvi_min must be less than cvi_max")

    sel_mode = entry_mode == "selective"
    diverging = entry_mode == "divergence"
    stoch_mode = entry_mode == "stoch"
    cmf_mode = entry_mode == "cmf"

    # ---------------- 1. Clean data ----------------
    df = data.copy()
    if "Datetime" in df.columns:
        df = df.set_index("Datetime")
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index), name="Datetime")
    if df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    o, h, l, c = (df[x].astype(float) for x in ("Open", "High", "Low", "Close"))
    v = df["Volume"].fillna(0).astype(float)
    n = len(df)

    opt_type = _detect_option_type(symbol, df)
    if sel_mode and opt_type not in ("CE", "PE"):
        raise ValueError(f"{symbol}: could not detect CE or PE from symbol or Option_Type column")
    is_ce = opt_type == "CE"
    is_pe = opt_type == "PE"

    # ---------------- 2. Indicators ----------------
    nan = pd.Series(np.nan, index=df.index)
    ok = lambda x: nan if x is None else x      # pandas_ta: None on short data

    macd = ta.macd(c, 12, 26, 9) if n else None
    df["rsi"] = ok(ta.rsi(c, length=14)) if n else nan
    df["macd"] = nan if macd is None else macd.filter(like="MACD_").iloc[:, 0]
    df["deltamacd"] = nan if macd is None else macd.filter(like="MACDh").iloc[:, 0]
    df["moment"] = c.diff(10)
    df["cci"] = ok(ta.cci(h, l, c, length=10)) if n else nan
    low14, high14 = l.rolling(14).min(), h.rolling(14).max()
    # slow stochastic (14, 3, 3): stk = %K, stoch_d = %D
    df["stk"] = (100 * (c - low14) / (high14 - low14).replace(0, np.nan)).rolling(3).mean()
    df["stoch_d"] = df["stk"].rolling(3).mean()
    df["ema_slow"] = c.ewm(span=ema_slow, adjust=False, min_periods=ema_slow).mean()

    has_vol = (v > 0).any()
    if not diverging and n and not has_vol:
        raise ValueError(f"{symbol}: CMF needs volume, but Volume is all zero")
    vol = v if has_vol else nan
    vsum = lambda w: vol.rolling(w).sum().replace(0, np.nan)
    flow = (((c - l) - (h - c)) / (h - l).replace(0, np.nan) * vol).fillna(0)
    df["obv"] = ok(ta.obv(c, v)) if has_vol else nan
    df["vwmacd"] = (c * vol).rolling(12).sum() / vsum(12) - (c * vol).rolling(26).sum() / vsum(26)
    df["cmf"] = flow.rolling(15).sum() / vsum(15)
    df["mfi"] = ok(ta.mfi(h, l, c, v, length=14)) if has_vol else nan

    # Chaikin Volatility: % change of EMA(High - Low) over cvi_length candles
    hl_ema = (h - l).ewm(span=cvi_length, adjust=False, min_periods=cvi_length).mean()
    df["cvi"] = (hl_ema / hl_ema.shift(cvi_length).replace(0, np.nan) - 1) * 100

    # name: (column, weight, bonus levels checked in order, default bonus)
    specs = {
        "MACD":   ("macd",      0.80, [(-1e-12, 1.10)], 0.95),
        "Hist":   ("deltamacd", 0.72, [(-1e-12, 1.10)], 0.95),
        "RSI":    ("rsi",       0.78, [(20, 1.25), (25, 1.15), (30, 1.05), (40, 1.0)], 0.90),
        "Stoch":  ("stk",       0.60, [(10, 1.20), (20, 1.10), (30, 1.0)], 0.88),
        "CCI":    ("cci",       0.70, [(-200, 1.25), (-150, 1.15), (-100, 1.05), (-50, 1.0)], 0.90),
        "MOM":    ("moment",    0.58, [(-1e-12, 1.05)], 0.95),
        "OBV":    ("obv",       0.90, [], 1.0),
        "VWMACD": ("vwmacd",    0.88, [(-1e-12, 1.10)], 0.95),
        "CMF":    ("cmf",       0.68, [(-0.2, 1.15), (-1e-12, 1.05)], 0.95),
        "MFI":    ("mfi",       0.95, [(15, 1.25), (20, 1.15), (30, 1.05), (40, 1.0)], 0.90),
    }
    values = {k: df[s[0]].replace([np.inf, -np.inf], np.nan).to_numpy(float)
              for k, s in specs.items()}
    for k, s in specs.items():
        df[s[0]] = values[k]

    for col, default in (("st_sig", 0), ("agree_count", 0), ("divergence_indicators", ""),
                         ("reason", ""), ("div_score", np.nan), ("div_score_label", ""),
                         ("div_score_breakdown", ""), ("ob_bull_active", False),
                         ("ob_top", np.nan), ("ob_bottom", np.nan), ("ob_bar", -1),
                         ("ob_confluence", ""), ("reject_reason", ""),
                         ("stoch_state", ""), ("entry_price", np.nan), ("sl_price", np.nan),
                         ("target_price", np.nan), ("exit_sig", 0),
                         ("exit_price", np.nan), ("exit_reason", "")):
        df[col] = default

    def put(row, **cols):
        for col, val in cols.items():
            df.iat[row, df.columns.get_loc(col)] = val

    def level_bonus(name, value):
        _, _, levels, default = specs[name]
        return next((m for limit, m in levels if value <= limit), default)

    # ---------------- 3. Bar-by-bar engine ----------------
    O, H, L, C = o.to_numpy(), h.to_numpy(), l.to_numpy(), c.to_numpy()
    price = C if source.lower() == "close" else L
    stk = df["stk"].to_numpy(float)
    std = df["stoch_d"].to_numpy(float)
    cvi = df["cvi"].to_numpy(float)
    cci = values["CCI"]
    rsi = values["RSI"]
    dmacd = values["Hist"]
    slow = df["ema_slow"].to_numpy(float)
    atr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                    axis=1).max(axis=1).rolling(14).mean().to_numpy()

    days = df.index.normalize().unique()
    first_day = days[-min(lookback_days, len(days))] if lookback_days and n else None
    now = pd.Timestamp(as_of) if as_of else pd.Timestamp.now("Asia/Kolkata").tz_localize(None)
    ob_lookback = ob_lookback_bars or max(pivot_period * 3, 20)
    sp = 0 if dontconfirm else 1

    pivots, obs, bears = [], [], []
    swing_high, used_high = None, None
    leg = 0
    last_i, last_day, last_leg = -10**9, None, None
    cmf = values["CMF"]
    cmf_low, rises, cmf_day = None, 0, None
    cmf_bar = -1
    cmf_used = False
    arm_bar = None          # PE selective: last oversold candle within stoch_arm_bars
    cci_dip_bar = None      # CE selective: last CCI < ce_cci_dip candle within ce_cci_lookback
    fired, rejected = [], []

    for i in range(n):
        # pivot low / high of bar i - pivot_period, confirmed now
        mid = i - pivot_period
        new_high = None
        if i >= 2 * pivot_period:
            left, right = slice(i - 2 * pivot_period, mid), slice(mid + 1, i + 1)
            if price[mid] < price[left].min() and price[mid] <= price[right].min():
                leg += 1
                recent_high = C[max(0, i - maxbars):i + 1].max()
                if (min_pivot_atr_mult <= 0 or np.isnan(atr[i]) or atr[i] == 0
                        or recent_high - price[mid] >= atr[i] * min_pivot_atr_mult):
                    pivots.insert(0, (i, price[mid]))
                    del pivots[max(20, maxpp):]
            if H[mid] > H[left].max() and H[mid] >= H[right].max():
                new_high = (i, H[mid])

        # ---- Order Blocks ----
        if C[i] < O[i]:
            bears.append(i)
        if (swing_high and swing_high[0] != used_high and not np.isnan(atr[i])
                and C[i] > swing_high[1]
                and C[i] - swing_high[1] >= ob_min_displacement_atr * atr[i]):
            used_high = swing_high[0]
            j = next((b for b in reversed(bears) if b < i), None)
            if j is not None and i - j <= ob_lookback:
                buf = ob_zone_buffer_atr_mult * atr[i]
                top, bottom = H[j] + buf, L[j] - buf
                if not any(z[0] == j for z in obs) and not (C[j + 1:i + 1] < bottom).any():
                    obs.append((j, top, bottom))
        swing_high = new_high or swing_high
        obs = [z for z in obs if i - z[0] <= ob_max_age_bars and not C[i] < z[2]]
        ob_active = bool(obs)
        if ob_active:
            j, top, bottom = min(obs, key=lambda z: abs(C[i] - (z[1] + z[2]) / 2))
            put(i, ob_bull_active=True, ob_top=top, ob_bottom=bottom, ob_bar=j)

        # ---- Intraday state reset & CMF ----
        day = df.index[i].date()
        new_day = day != cmf_day
        if new_day:
            cmf_day, cmf_low, rises, cmf_used = day, None, 0, False
            arm_bar, cci_dip_bar = None, None
        x = cmf[i]
        rises = rises + 1 if not new_day and i and x > cmf[i - 1] else 0
        if x >= cmf_level:
            cmf_used = False
        if x < cmf_level and not cmf_used:
            cmf_low = x if cmf_low is None else min(cmf_low, x)
            cmf_bar = i
        elif cmf_low is not None and i - cmf_bar > cmf_valid_bars:
            cmf_low = None
        cmf_depth = cmf_low
        cmf_ready = cmf_depth is not None and rises >= cmf_rise_bars
        if x > 0:
            cmf_low = None

        # ---- Stochastic state (legacy stoch mode + selective PE arm) ----
        armed = (not new_day and i > 0
                 and stk[i - 1] < stoch_level and std[i - 1] < stoch_level)
        stoch_ready = armed and stk[i] > stoch_level and rises >= stoch_cmf_rise_bars

        if stk[i] < stoch_level and std[i] < stoch_level:
            arm_bar = i
        elif arm_bar is not None and i - arm_bar > stoch_arm_bars:
            arm_bar = None

        if not new_day and i > 0 and cci[i - 1] < ce_cci_dip:
            cci_dip_bar = i - 1
        elif cci_dip_bar is not None and i - cci_dip_bar > ce_cci_lookback:
            cci_dip_bar = None

        if stoch_mode:
            put(i, stoch_state="ARMED" if stk[i] < stoch_level and std[i] < stoch_level else "")
        elif sel_mode and is_pe and arm_bar is not None:
            put(i, stoch_state="ARMED")

        if i < max(2 * pivot_period, 1):
            continue

        # ---- Divergences ----
        hits = {}
        for name, (_, weight, levels, default) in (specs.items() if diverging else ()):
            s = values[name]
            if not (dontconfirm or s[i] > s[i - 1] or C[i] > C[i - 1]):
                continue
            a, pa, ca = s[i - sp], price[i - sp], C[i - sp]
            if np.isnan(a):
                continue
            bonus = 1.0 if name == "OBV" else next(
                (m for limit, m in levels if a <= limit), default)

            for is_regular, enabled, type_mult in ((True, regular, 1.10), (False, hidden, 0.95)):
                if not enabled:
                    continue
                for pbar, pval in pivots[:maxpp]:
                    length = i - pbar + pivot_period
                    if length > maxbars:
                        break
                    if length <= 5 or length > i:
                        continue
                    b = s[i - length]
                    diverges = (a > b and pa < pval) if is_regular else (a < b and pa > pval)
                    if not diverges:
                        continue
                    span, cb = length - sp, C[i - length]
                    k = np.arange(1, span)
                    between = i - sp - k
                    if not ((s[between] >= a - (a - b) / span * k).all()
                            and (C[between] >= ca - (ca - cb) / span * k).all()):
                        continue
                    window = s[i - length:i - sp + 1]
                    srng = np.ptp(window[~np.isnan(window)])
                    crng = np.ptp(C[i - length:i - sp + 1])
                    slope = 1.0
                    if srng > 0 and crng > 0:
                        r = (abs(a - b) / srng) / max(abs(ca - cb) / crng, 0.05)
                        if r > 0:
                            slope = next((m for limit, m in ((3, 1.20), (2, 1.15), (1.5, 1.10),
                                          (1, 1.05), (0.5, 1.0)) if r >= limit), 0.90)
                    score = min(weight * type_mult * bonus * slope * 100, 100)
                    hits[name] = max(hits.get(name, 0), score)
                    break

        # ---- Selective CE / PE entry ----
        sel_tag = ""
        if sel_mode:
            rng = H[i] - L[i]
            body_pct = (C[i] - O[i]) / rng if rng > 0 else 0.0
            cmf_up = rises >= 1

            if is_ce and body_pct > ce_min_body_pct and cmf_up:
                ce_cont = (ob_active and C[i] > H[i - 1]
                           and not np.isnan(dmacd[i]) and not np.isnan(dmacd[i - 1])
                           and dmacd[i] > dmacd[i - 1])
                ce_rev = (cci_dip_bar is not None
                          and not np.isnan(cci[i - 1]) and not np.isnan(cci[i])
                          and cci[i - 1] <= 0.0 < cci[i])
                if ce_cont:
                    hits["Hist"] = 75.0
                    hits["CMF"] = min(specs["CMF"][1] * level_bonus("CMF", cmf[i]) * 100, 100)
                    sel_tag = f"CE_OB_CONT body={body_pct:.0%} dmacd_up cmf={cmf[i - 1]:.3f}->{cmf[i]:.3f}"
                elif ce_rev:
                    hits["CCI"] = 80.0
                    hits["CMF"] = min(specs["CMF"][1] * level_bonus("CMF", cmf[i]) * 100, 100)
                    sel_tag = f"CE_CCI_REV body={body_pct:.0%} cci={cci[i - 1]:.1f}->{cci[i]:.1f} cmf={cmf[i]:.3f}"

            elif is_pe:
                pe_ready = (arm_bar is not None and i > arm_bar
                            and stk[i - 1] <= stoch_level < stk[i]
                            and cmf_up
                            and not np.isnan(rsi[i]) and rsi[i] < pe_max_rsi)
                if pe_ready:
                    hits["Stoch"] = min(specs["Stoch"][1] * level_bonus("Stoch", stk[arm_bar]) * 100, 100)
                    hits["CMF"] = min(specs["CMF"][1] * level_bonus("CMF", cmf[i]) * 100, 100)
                    hits["RSI"] = min(specs["RSI"][1] * level_bonus("RSI", rsi[i]) * 100, 100)
                    sel_tag = (f"PE_STOCH_REV armed={df.index[arm_bar]:%H:%M} "
                               f"k={stk[i]:.1f} rsi={rsi[i]:.1f} cmf={cmf[i - 1]:.3f}->{cmf[i]:.3f}")

        # ---- CMF entry ----
        if cmf_mode and cmf_ready:
            hits["CMF"] = 0.68 * (1.15 if cmf_depth <= -0.2 else 1.05) * 100

        # ---- Stochastic entry ----
        if stoch_mode and stoch_ready:
            for name, value in (("Stoch", stk[i - 1]), ("CMF", cmf[i])):
                hits[name] = min(specs[name][1] * level_bonus(name, value) * 100, 100)

        obv_solo = list(hits) == ["OBV"]
        if not hits or (diverging and len(hits) < min_count and not obv_solo):
            continue

        # ---- Score + OB confluence ----
        ranked = sorted(hits.values(), reverse=True)
        score = max(min(sum(ranked[:k]) / k * min(1 + 0.05 * (k - 1), 1.35), 100)
                    for k in range(1, len(ranked) + 1))
        note, mult = "", 1.0
        if use_order_block_confluence or require_ob_confluence:
            for _, top, bottom in obs:
                if bottom <= L[i] <= top:
                    note, mult = f"OB_CONFLUENCE[{bottom:.1f}-{top:.1f}]", 1.20
                    break
                if mult < 1.08 and 0 < L[i] - top <= top - bottom:
                    note, mult = f"OB_NEAR[{bottom:.1f}-{top:.1f}]", 1.08
        if use_order_block_confluence:
            score = min(score * mult, 100)
        if require_ob_confluence and not note:
            continue

        # ---- Signal filters ----
        ts = df.index[i]
        in_midday = avoid_midday and (midday_start <= ts.time() < midday_end)
        if ((start_time and ts.time() < start_time)
                or (end_time and ts.time() > end_time)
                or (sel_mode and (in_midday or ts.time() > last_entry))
                or (diverging and not (stk[max(0, i - stoch_lookback + 1):i + 1]
                                       <= stoch_oversold).any())
                or (diverging and one_signal_per_pivot and leg == last_leg)
                or (ts.date() == last_day and i - last_i < cooldown_candles)
                or (closed_candle_only and ts + pd.Timedelta(minutes=candle_minutes) > now)):
            continue

        label = ("VERY STRONG 🔥🔥🔥" if score >= 80 else "STRONG 🔥🔥" if score >= 65 else
                 "MODERATE 🔥" if score >= 50 else "WEAK ⚠️" if score >= 35 else "VERY WEAK ❄️")
        names = ", ".join(hits)
        if sel_mode:
            tag = sel_tag
        elif diverging:
            tag = "MULTI_INDICATOR_BULLISH_DIVERGENCE"
        elif stoch_mode:
            tag = (f"STOCH_20_CROSS prev_k={stk[i - 1]:.1f} prev_d={std[i - 1]:.1f} "
                   f"k={stk[i]:.1f} cmf={cmf[i - 1]:.3f}->{cmf[i]:.3f}")
        else:
            tag = f"CMF_DIP_RISE cmf={cmf[i]:.3f} low={cmf_depth:.3f}"

        # ---- CVI filter (cmf and divergence modes only) ----
        if not (stoch_mode or sel_mode) and not cvi_min < cvi[i] < cvi_max:
            why = ("no CVI yet" if np.isnan(cvi[i]) else
                   f"at/below min {cvi_min}" if cvi[i] <= cvi_min else
                   f"at/above max {cvi_max}")
            if first_day is None or ts >= first_day:
                put(i, reject_reason=(f"REJECTED CVI={cvi[i]:.2f} ({why}) "
                                      f"| {tag} | div_score={score:.1f}"))
                rejected.append(i)
            continue

        # ---- Trade accepted ----
        last_i, last_day, last_leg = i, ts.date(), leg
        if sel_mode and is_pe:
            arm_bar = None                            # one trade per oversold arm
        if cmf_mode:
            cmf_low, cmf_used = None, x < cmf_level
        if first_day is not None and ts < first_day:
            continue

        put(i, st_sig=1, agree_count=len(hits), divergence_indicators=names,
            div_score=round(score, 2), div_score_label=label, ob_confluence=note,
            div_score_breakdown=" | ".join(
                f"{k}={x:.1f}" for k, x in sorted(hits.items(), key=lambda t: -t[1])),
            reason=(f"{tag} | agree={len(hits)} "
                    f"| indicators=({names}) | stoch_k={stk[i]:.1f} "
                    f"| cvi={cvi[i]:.2f} "
                    f"| div_score={score:.1f} ({label})"
                    f"{' | ' + note if note else ''}"
                    f"{' | OBV_SOLO' if obv_solo else ''}")[:250])
        fired.append(i)

    if showlast:
        for i in fired[:-1]:
            put(i, st_sig=0, agree_count=0, divergence_indicators="", reason="",
                div_score=np.nan, div_score_label="", div_score_breakdown="", ob_confluence="")
        fired = fired[-1:]

    # ---------------- 4. Exits ----------------
    pe_trail_mode = sel_mode and is_pe
    free_from = 0
    for i in fired:
        e = i + 1                              # enter at the next candle's open
        if (e < free_from or e >= n or np.isnan(atr[i]) or atr[i] <= 0
                or O[e] <= 5.0
                or df.index[e].date() != df.index[i].date()
                or df.index[e].time() > last_entry):
            continue
        entry = O[e]
        stop = entry - stop_atr * atr[i]
        target = np.nan if pe_trail_mode else entry + target_atr * atr[i]
        above_slow = pe_trail_mode and not np.isnan(slow[i]) and C[i] > slow[i]

        put(e, entry_price=entry, sl_price=stop, target_price=target)
        free_from = n                          # stays open unless an exit is found
        for j in range(e, n):
            closed = df.index[j] + pd.Timedelta(minutes=candle_minutes) <= now
            day_over = (df.index[j + 1].date() != df.index[j].date() if j + 1 < n
                        else df.index[j].date() < now.date())
            if df.index[j].time() >= square_off:
                exit_price, why = O[j], "SQUARE_OFF"
            elif O[j] <= stop:
                exit_price, why = O[j], "STOP"
            elif not pe_trail_mode and O[j] >= target:
                exit_price, why = O[j], "TARGET"
            elif L[j] <= stop:                 # checked before target: worst case
                exit_price, why = stop, "STOP"
            elif not pe_trail_mode and H[j] >= target:
                exit_price, why = target, "TARGET"
            elif pe_trail_mode and closed and above_slow and not np.isnan(slow[j]) and C[j] < slow[j]:
                exit_price, why = C[j], "TRAIL"
            elif not pe_trail_mode and closed and j - e + 1 >= max_bars:
                exit_price, why = C[j], "TIME"
            elif closed and day_over:
                exit_price, why = C[j], "DAY_END"
            else:
                if pe_trail_mode and closed and not np.isnan(slow[j]) and C[j] > slow[j]:
                    above_slow = True
                continue
            put(j, exit_sig=1, exit_price=exit_price, exit_reason=why)
            free_from = j + 1
            break

    if verbose:
        print(f"{symbol} [{opt_type or 'N/A'} | {entry_mode}]: {n} candles, {len(fired)} signals, "
              f"{len(rejected)} rejected by CVI filter")
        for i in fired[-10:]:
            print(f"  {df.index[i]}  close={C[i]:.2f}  {df['reason'].iat[i]}")
        done = df[df["exit_sig"] == 1]
        if len(done):
            pts = done["exit_price"].to_numpy() - df.loc[df["entry_price"].notna(),
                                                         "entry_price"].to_numpy()[:len(done)]
            print(f"  closed trades={len(pts)} win%={100 * (pts > 0).mean():.1f} "
                  f"avg points={pts.mean():.2f} total points={pts.sum():.2f} (before costs)")
        for i in rejected:
            print(f"  {df.index[i]}  close={C[i]:.2f}  {df['reject_reason'].iat[i]}")
    return df









# for my market alerts
def tele_msg(msg):
    # Replace YOUR_BOT_TOKEN with your bot token obtained from BotFather
    bot_token1 = Telegram_token.telegram_token

    # Group Chat ID
    chat_id1 = Telegram_token.chat_id

    # Replace MESSAGE_TEXT with the text of the message you want to send
    message_text = " My Market Alerts Super Trend Strategy "+msg

    # Send the message using the sendMessage method of the Telegram Bot API
    url1 = f'https://api.telegram.org/bot{bot_token1}/sendMessage?chat_id={chat_id1}&text={message_text}'
    response = requests.get(url1)


Long_Trade_File = 'SuperTrend_Long.xlsx'
Short_Trade_File = 'SuperTrend_Short.xlsx'


# Create Excel Sheet only of it Needed or first time
def Long_create_excel_sheet(filename):
    if not os.path.exists(filename):
        columns = ['Symbol', 'Entry Time', 'Buy Price', 'Target Price','Sprice', 'Qty', 'Exit Time', 'Sell Price', 'Points',
                   'Brokerage', 'Profit/Loss', 'Trade Status']
        df = pd.DataFrame(columns=columns)
        df.to_excel(filename, index=False)
        print(f"{filename} created successfully!")
    else:
        print(f"{filename} already exists.")


Long_create_excel_sheet(Long_Trade_File)


# Create Excel Sheet only of it Needed or first time
def Short_create_excel_sheet(filename):
    if not os.path.exists(filename):
        columns = ['Symbol', 'Entry Time', 'Buy Price', 'Target Price','Sprice', 'Qty', 'Exit Time', 'Sell Price', 'Points',
                   'Brokerage', 'Profit/Loss', 'Trade Status']
        df = pd.DataFrame(columns=columns)
        df.to_excel(filename, index=False)
        print(f"{filename} created successfully!")
    else:
        print(f"{filename} already exists.")


Short_create_excel_sheet(Short_Trade_File)


def update_target_price(ticker, new_buy_price, tradefile):
    try:
        # Load the Excel file
        df = pd.read_excel(tradefile)
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        return

    # Find the row(s) where Symbol matches and Trade Status is OPEN
    index = df[(df['Symbol'] == ticker) & (df['Trade Status'] == 'OPEN')].index

    if not index.empty:
        idx = index[0]  # Only update the first open trade
        df.at[idx, 'Target_Price'] = new_buy_price

        # Save the updated DataFrame
        df.to_excel(tradefile, index=False)
        print(f"Buy Price updated for {ticker}")
    else:
        print(f"No open trade found for {ticker}")

def update_buy_price(ticker, new_buy_price, tradefile):
    try:
        # Load the Excel file
        df = pd.read_excel(tradefile)
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        return

    # Find the row(s) where Symbol matches and Trade Status is OPEN
    index = df[(df['Symbol'] == ticker) & (df['Trade Status'] == 'OPEN')].index

    if not index.empty:
        idx = index[0]  # Only update the first open trade
        df.at[idx, 'Sprice'] = new_buy_price

        # Save the updated DataFrame
        df.to_excel(tradefile, index=False)
        print(f"Buy Price updated for {ticker}")
    else:
        print(f"No open trade found for {ticker}")
# Update Long trade entry
def update_long_trades(ticker, entry_time, BuyPrice, target_price,Sprice ,qty, tradefile):
    workbook = load_workbook(filename=tradefile)
    worksheet = workbook.active

    new_row = [ticker, entry_time, BuyPrice, target_price,Sprice, qty, '', '', '', '', '', 'OPEN']
    worksheet.append(new_row)

    workbook.save(tradefile)


# Update Long trade entry
def update_Short_trades(ticker, entry_time, SellPrice, target_price,Sprice, qty, filename):
    workbook = load_workbook(filename)
    worksheet = workbook.active

    new_row = [ticker, entry_time, '', target_price,Sprice, qty, '', SellPrice, '', '', '', 'OPEN']
    worksheet.append(new_row)

    workbook.save(filename)


def all_trade_files():
    files = [Long_Trade_File, Short_Trade_File]
    merged_df = pd.concat([pd.read_excel(file) for file in files], ignore_index=True)
    merged_df.to_excel('All_Trades.xlsx', index=False)
    return 'All_Trades.xlsx saved successfully.'


# Call the function
all_trade_files()


# data = get_cash_market_data('INFY', '5m')
# super_trend(data)


# Symbol = 'INFY'
# Entry_Time = '2024-12-30 09:35:00'
# Buy_Price = 350
# Target_Price = 377
# Qty = 600
# Exit_Time = '2025-01-29 10:40:00'
# Sell_Price = 378
# Points = Sell_Price - Buy_Price
# Brokerage = (Buy_Price*Qty)+(Sell_Price*Qty) * 0.00015
# Profit_Loss = (Points * Qty) - Brokerage
# Trade_Status = 'Target Hit'

# update_long_trades(Symbol,Entry_Time,Buy_Price,Target_Price,Qty,Long_Trade_File)

# Function to close long trade
def close_long_trade(ticker, exit_time, sell_price, points, brokerage, profit_loss, trade_status, tradefile):
    df = pd.read_excel(tradefile)
    index = df[(df['Symbol'] == ticker) & (df['Trade Status'] == 'OPEN')].index

    if not index.empty:
        idx = index[0]
        df.at[idx, 'Exit Time'] = exit_time
        df.at[idx, 'Sell_Price'] = sell_price
        df.at[idx, 'Points'] = points
        df.at[idx, 'Brokerage'] = brokerage
        df.at[idx, 'Profit/Loss'] = profit_loss
        df.at[idx, 'Trade Status'] = trade_status

        df.to_excel(tradefile, index=False)
        print(f"Trade closed for {ticker}")
    else:
        print(f"No open trade found for {ticker}")


# Function to close long trade
def close_short_trade(ticker, exit_time, buy_price, points, brokerage, profit_loss, trade_status, tradefile):
    df = pd.read_excel(tradefile)
    index = df[(df['Symbol'] == ticker) & (df['Trade Status'] == 'OPEN')].index

    if not index.empty:
        idx = index[0]
        df.at[idx, 'Exit Time'] = exit_time
        df.at[idx, 'Buy_Price'] = buy_price
        df.at[idx, 'Points'] = points
        df.at[idx, 'Brokerage'] = brokerage
        df.at[idx, 'Profit/Loss'] = profit_loss
        df.at[idx, 'Trade Status'] = trade_status

        df.to_excel(tradefile, index=False)
        print(f"Trade closed for {ticker}")
    else:
        print(f"No open trade found for {ticker}")


# Define the required times
required_times =  [
    (9, 15), (9, 18), (9, 21), (9, 24), (9, 27), (9, 30), (9, 33), (9, 36), (9, 39), (9, 42), (9, 45), (9, 48), (9, 51), (9, 54), (9, 57),
    (10, 0), (10, 3), (10, 6), (10, 9), (10, 12), (10, 15), (10, 18), (10, 21), (10, 24), (10, 27), (10, 30), (10, 33), (10, 36), (10, 39), (10, 42), (10, 45), (10, 48), (10, 51), (10, 54), (10, 57),
    (11, 0), (11, 3), (11, 6), (11, 9), (11, 12), (11, 15), (11, 18), (11, 21), (11, 24), (11, 27), (11, 30), (11, 33), (11, 36), (11, 39), (11, 42), (11, 45), (11, 48), (11, 51), (11, 54), (11, 57),
    (12, 0), (12, 3), (12, 6), (12, 9), (12, 12), (12, 15), (12, 18), (12, 21), (12, 24), (12, 27), (12, 30), (12, 33), (12, 36), (12, 39), (12, 42), (12, 45), (12, 48), (12, 51), (12, 54), (12, 57),
    (13, 0), (13, 3), (13, 6), (13, 9), (13, 12), (13, 15), (13, 18), (13, 21), (13, 24), (13, 27), (13, 30), (13, 33), (13, 36), (13, 39), (13, 42), (13, 45), (13, 48), (13, 51), (13, 54), (13, 57),
    (14, 0), (14, 3), (14, 6), (14, 9), (14, 12), (14, 15), (14, 18), (14, 21), (14, 24), (14, 27), (14, 30), (14, 33), (14, 36), (14, 39), (14, 42), (14, 45), (14, 48), (14, 51), (14, 54), (14, 57),
    (15, 0), (15, 3), (15, 6), (15, 9), (15, 12), (15, 15), (15, 18), (15, 21), (15, 24), (15, 27), (15, 30)
]


# Define a function to check if the current time matches any of the required times
def is_required_time():
    current_time = dt.datetime.now(pytz.timezone('Asia/Kolkata')).time()
    return any(current_time.hour == hour and current_time.minute == minute for hour, minute in required_times)


# Initialize spot prices dictionary
spot_prices1 = {ticker: None for ticker in Tickers}

# Get instrument codes for tickers
ticker_codes = {ticker: str(instrument_df[instrument_df['Name'] == ticker]['ScripCode'].values[0]) for ticker in
                Tickers}

# Getting the List for Streaming Data
req_list = []
for s in Tickers:
    code = str(scripcode_lookup(instrument=instrument_df, symbol=s))
    req = {"Exch": "N", "ExchType": "D", "ScripCode": code}

    req_list.append(req)


# Define the callback function for incoming data
def on_message(ws, message):
    global spot_prices1
    data = json.loads(message)
    #print(data)
    if data:
        ticker_symbol = instrument_df[instrument_df['ScripCode'] == data[0]['Token']]['Name'].iloc[0]
        last_rate = data[0]['LastRate']
        spot_prices1[ticker_symbol] = last_rate

    # Subscribe to real-time data feed in a separate thread


# req_list = [{"Exch": "N", "ExchType": "C", "ScripCode": code} for code in ticker_codes.values()]
req_data = client.Request_Feed('mf', 's', req_list)
client.connect(req_data)


# function for Subscribing Data
def subscribe_data():
    client.receive_data(on_message)

import requests

def send_to_ui(symbol: str, price: float):
    try:
        # First, try to update the ticker
        res = requests.post("https://algotrading-ufvn.onrender.com/update-ticker", json={
            "symbol": symbol,
            "price": price
        })

        # If symbol is not found (not added yet), auto-add and retry
        if res.status_code == 404:
            print(f"⚠️ {symbol} not found in ticker list. Adding it now...")
            add_res = requests.post("http://localhost:8000/add-tickers", json={
                "tickers": [symbol]
            })
            if add_res.status_code == 200:
                print(f"✅ {symbol} added. Retrying update...")
                # Retry update
                retry_res = requests.post("http://localhost:8000/update-ticker", json={
                    "symbol": symbol,
                    "price": price
                })
                if retry_res.status_code == 200:
                    print(f"📈 Pushed to UI: {symbol} → ₹{price}")
                else:
                    print(f"❌ Failed to push after retry: {retry_res.status_code}")
            else:
                print(f"❌ Failed to auto-add {symbol}: {add_res.status_code}")

        elif res.status_code == 200:
            print(f"📈 Pushed to UI: {symbol} → ₹{price}")
        else:
            print(f"❌ Failed to push: {res.status_code}")
    except Exception as e:
        print(f"🔥 Error pushing to UI: {e}")
# Algo Start Here
start = dt.datetime.now(pytz.timezone('Asia/Kolkata'))
closetime = start.replace(hour=START_TIME[0], minute=START_TIME[1], second=START_TIME[2])
interval = (closetime-start).total_seconds()
if interval > 0:
    print('Algo will Run at ', START_TIME[0], ':', START_TIME[1], ':', START_TIME[2], ' Remaining Time Left = ',
          interval, ' sec')
    time.sleep(interval)
    print('Algo Starting Now!!!')

data_list = {}

for h in Tickers:

    data_fut = get_cash_market_data(h, '3m')
    data_fut.drop(data_fut.tail(1).index, inplace=True)
    df = get_cash_market_data_3('3m')
    data_fut =super_trend(h,data_fut)

    data_list[h] = data_fut

super_Trend_Long = pd.read_excel(Long_Trade_File)
Long_Open_Position = super_Trend_Long[(super_Trend_Long['Trade Status'] == 'OPEN')]

super_Trend_Short = pd.read_excel(Short_Trade_File)
Short_Open_Position = super_Trend_Short[(super_Trend_Short['Trade Status'] == 'OPEN')]

# Adding Multi Thread Process to run Streaming data and Main algo at the same time
streaming_thread = threading.Thread(target=subscribe_data)
streaming_thread.daemon = True
streaming_thread.start()

time.sleep(5)

endTime = dt.datetime.now(pytz.timezone('Asia/Kolkata')).replace(hour=EXIT_TIME[0], minute=EXIT_TIME[1],
                                                                 second=EXIT_TIME[2])
# ── track processed candle minutes to avoid double-fire ──────
last_processed_minute = {}  # {ticker: (hour, minute)}



while dt.datetime.now(pytz.timezone('Asia/Kolkata')) < endTime:

    try:

        for i in Tickers:

            now_ist = dt.datetime.now(pytz.timezone('Asia/Kolkata'))
            current_minute = (now_ist.hour, now_ist.minute)

            

            if spot_prices1[i] is None:
                time.sleep(0.5)
                continue

            send_to_ui(i, spot_prices1[i])
            time.sleep(0.5)

            # ════════════════════════════════════════════════════
            # BLOCK A — SIGNAL + ENTRY
            # Runs only once per 5-min candle per ticker
            # ════════════════════════════════════════════════════
            if is_required_time() and last_processed_minute.get(i) != current_minute:

                last_processed_minute[i] = current_minute  # mark this candle done

                try:
                    data_fut = get_cash_market_data(i, '3m')
                    print("###################################################################")
                    print('Spot prices of', i, ' ', spot_prices1[i])
                    print(now_ist.strftime("%d-%b-%Y %I:%M:%S%p"))
                    print("###################################################################")
                except Exception as e:
                    print(f"⚠️ Skipping {i}: {e}")
                    continue

                data_fut.drop(data_fut.tail(1).index, inplace=True)
                df = get_cash_market_data_3('3m')
                data_fut =super_trend(i, data_fut)
                data_list[i] = data_fut

                super_Trend_Long = pd.read_excel(Long_Trade_File)
                Long_Open_Position = super_Trend_Long[super_Trend_Long['Trade Status'] == 'OPEN']
                super_Trend_Short = pd.read_excel(Short_Trade_File)
                Short_Open_Position = super_Trend_Short[super_Trend_Short['Trade Status'] == 'OPEN']

                # ── LONG ENTRY ────────────────────────────────
                if (data_list[i]["st_sig"].tail(3) == 1).any():

                    all_trade_files()
                    open_trades_df = pd.read_excel('All_Trades.xlsx')
                    open_trade_count = len(open_trades_df[open_trades_df['Trade Status'] == 'OPEN'])

                    if open_trade_count >= Max_Position:
                        print("Maximum Position Reached. No New Position.")
                        continue

                    if i in Long_Open_Position['Symbol'].values:
                        print(f"{i} already in Long Open Position. Skipping.")
                        continue

                    current_price  = float(spot_prices1[i])
                    Trade_quantity = 65
                    Target_Price   = current_price + Take_Profit
                    Sprice         = current_price - 10
                    entry_time     = dt.datetime.now(UTC).strftime("%d-%b-%Y %I:%M%p")
                    BuyPrice       = current_price

                    update_long_trades(i, entry_time, BuyPrice, Target_Price, Sprice, Trade_quantity, Long_Trade_File)
                    tele_msg(
                        f"Long Entry: {i} | Qty: {Trade_quantity} | "
                        f"Buy: {BuyPrice} | Target: {Target_Price} | SL: {Sprice}"
                    )

                    super_Trend_Long   = pd.read_excel(Long_Trade_File)
                    Long_Open_Position = super_Trend_Long[super_Trend_Long['Trade Status'] == 'OPEN']

            # ════════════════════════════════════════════════════
            # BLOCK B — SL / TARGET / TRAILING / TIMEOUT
            # Runs EVERY loop iteration (~every 0.5s)
            # NOT inside is_required_time — fires in real time
            # ════════════════════════════════════════════════════

            # Re-read positions fresh for exit checks
            super_Trend_Long   = pd.read_excel(Long_Trade_File)
            Long_Open_Position = super_Trend_Long[super_Trend_Long['Trade Status'] == 'OPEN']

            if i not in Long_Open_Position['Symbol'].values:
                continue  # nothing open, skip all exit checks

            trade_row      = Long_Open_Position[Long_Open_Position['Symbol'] == i]
            BuyPrice       = float(trade_row['Buy Price'].values[0])
            Target_Price   = float(trade_row['Target Price'].values[0])
            S_Price        = float(trade_row['Sprice'].values[0])
            Trade_quantity = int(trade_row['Qty'].values[0])
            current_price  = float(spot_prices1[i])

            profit_from_entry = current_price - BuyPrice

            print(f"  📊 {i} | Buy:{BuyPrice} | Now:{current_price} | "
                  f"Target:{Target_Price} | SL:{S_Price} | PnL:{round(profit_from_entry,2)}")

            # ── B1: TRAILING SL + STAGED TARGET ───────────────
            # Logic:
            #   Target steps up in 10s: 10 → 20 → 30 → 40 → 50 (capped at 50)
            #   SL trails in 5-point steps, always one step behind price,
            #   and never moves backward — locks in profit already gained
            Target_Step = 10
            SL_Step     = 5
            Max_Target_Offset = 50   # target stops climbing after entry+50

            if profit_from_entry >= SL_Step:

                # ── Target: steps in 10s, capped at Max_Target_Offset ──
                target_steps = int(profit_from_entry // Target_Step)
                new_target   = BuyPrice + min((target_steps + 1) * Target_Step, Max_Target_Offset)
                new_target   = max(new_target, Target_Price)   # never move Target down

                # ── SL: trails in 5-point steps, one step behind price ──
                sl_steps = int(profit_from_entry // SL_Step)
                new_sl   = BuyPrice + ((sl_steps - 2) * SL_Step)
                new_sl   = max(new_sl, S_Price)   # never move SL down — locks in profit already gained

                if new_sl > S_Price or new_target > Target_Price:
                    print(f"  📈 TRAILING SL: {S_Price} → {new_sl}  |  TARGET: {Target_Price} → {new_target}  [{i}]")
                    tele_msg(f"📈 Trail Update: {i} | SL: {S_Price}→{new_sl} | Target: {Target_Price}→{new_target}")

                    # Update Sprice (SL column) in Excel
                    update_buy_price(i, new_sl, Long_Trade_File)      # updates Sprice column
                    # Update Target Price column in Excel
                    update_target_price(i, new_target, Long_Trade_File)

                    # Refresh local variables after update
                    super_Trend_Long   = pd.read_excel(Long_Trade_File)
                    Long_Open_Position = super_Trend_Long[super_Trend_Long['Trade Status'] == 'OPEN']
                    trade_row          = Long_Open_Position[Long_Open_Position['Symbol'] == i]
                    S_Price            = float(trade_row['Sprice'].values[0])
                    Target_Price       = float(trade_row['Target Price'].values[0])

                

            # ── B2: HARD SL HIT ──────────────────────────────
            # Check SL BEFORE target so trailing SL fires first
            if current_price <= S_Price:
                print(f"  🔴 SL HIT → {i} | Price:{current_price} | SL:{S_Price}")
                Exit_Time   = dt.datetime.now(UTC).strftime("%d-%b-%Y %I:%M%p")
                Sell_Price  = current_price
                Points      = Sell_Price - BuyPrice
                Brokerage   = ((BuyPrice * Trade_quantity) + (Sell_Price * Trade_quantity)) * 0.00015
                Profit_Loss = (Points * Trade_quantity) - Brokerage
                Trade_Status = "SL Hit"

                close_long_trade(i, Exit_Time, Sell_Price, Points, Brokerage, Profit_Loss, Trade_Status, Long_Trade_File)
                tele_msg(f"🔴 SL Hit: {i} | Exit: {Sell_Price} | P/L: {Profit_Loss}")

                super_Trend_Long   = pd.read_excel(Long_Trade_File)
                Long_Open_Position = super_Trend_Long[super_Trend_Long['Trade Status'] == 'OPEN']
                continue

            # ── B3: TARGET HIT ────────────────────────────────
            if current_price >= Target_Price:
                print(f"  🎯 TARGET HIT → {i} | Price:{current_price} | Target:{Target_Price}")
                Exit_Time   = dt.datetime.now(UTC).strftime("%d-%b-%Y %I:%M%p")
                Sell_Price  = current_price
                Points      = Sell_Price - BuyPrice
                Brokerage   = ((BuyPrice * Trade_quantity) + (Sell_Price * Trade_quantity)) * 0.00015
                Profit_Loss = (Points * Trade_quantity) - Brokerage
                Trade_Status = "Target Hit"

                close_long_trade(i, Exit_Time, Sell_Price, Points, Brokerage, Profit_Loss, Trade_Status, Long_Trade_File)
                tele_msg(f"🎯 Target Hit: {i} | Exit: {Sell_Price} | P/L: {Profit_Loss}")

                super_Trend_Long   = pd.read_excel(Long_Trade_File)
                Long_Open_Position = super_Trend_Long[super_Trend_Long['Trade Status'] == 'OPEN']
                continue

            # ── B4: EXIT TIME OUT ─────────────────────────────
            # Exit 5 minutes before end time
            exit_cutoff = now_ist.replace(
                hour=EXIT_TIME[0],
                minute=max(EXIT_TIME[1] - 5, 0),
                second=EXIT_TIME[2]
            )
            if now_ist >= exit_cutoff:
                print(f"  ⏰ TIME OUT → {i}")
                Exit_Time   = dt.datetime.now(UTC).strftime("%d-%b-%Y %I:%M%p")
                Sell_Price  = current_price
                Points      = Sell_Price - BuyPrice
                Brokerage   = ((BuyPrice * Trade_quantity) + (Sell_Price * Trade_quantity)) * 0.00015
                Profit_Loss = (Points * Trade_quantity) - Brokerage
                Trade_Status = "Exit Time Out"

                close_long_trade(i, Exit_Time, Sell_Price, Points, Brokerage, Profit_Loss, Trade_Status, Long_Trade_File)
                tele_msg(f"⏰ Time Out: {i} | Exit: {Sell_Price} | P/L: {Profit_Loss}")

                super_Trend_Long   = pd.read_excel(Long_Trade_File)
                Long_Open_Position = super_Trend_Long[super_Trend_Long['Trade Status'] == 'OPEN']
                continue

    except Exception as e:
        ct = dt.datetime.now().strftime("%d-%b-%Y %I:%M%p")
        error_message = f"{ct} - An error occurred: {e}"
        print("Error:", e)
        print("Oops!", e.__class__, "occurred.")
        tele_msg(error_message)
        with open("error_log.txt", "a") as error_log_file:
            error_log_file.write(error_message + "\n")
        # ✅ NO raise — bot stays alive on any error
        time.sleep(2)
           # error_log_file.write(error_message+"\n")
        raise ValueError("I have raised an Exception in main")
        time.sleep(2)
