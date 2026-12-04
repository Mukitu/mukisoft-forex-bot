import os
import json
import joblib
import requests
import yfinance as yf
import pandas as pd
import numpy as np

BOT_TOKEN = "9092175211:AAEVab7kLFvNdwy5uZ7Syzq3rUSOzGe3iyE"
CHAT_ID = "5404601033"
STATE_FILE = "bot_state.json"

PAIRS = {
    "USDJPY": "USDJPY=X",
    "XAUUSD": "GC=F"
}

def send_tg(msg):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    requests.post(url, data={"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"})

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {"balance": 10.0, "loss_streak": 0, "pending_loss": 0.0, "last_update_id": 0}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)

def build_features(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.copy().dropna()
    delta = df['Close'].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, min_periods=14).mean()
    df['RSI'] = 100 - (100 / (1 + (gain / loss)))
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_Hist'] = df['MACD'] - df['MACD'].ewm(span=9, adjust=False).mean()
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['EMA_200'] = df['Close'].ewm(span=200, adjust=False).mean()
    tr = pd.concat([df['High'] - df['Low'], (df['High'] - df['Close'].shift()).abs(), (df['Low'] - df['Close'].shift()).abs()], axis=1).max(axis=1)
    df['ATR'] = tr.ewm(alpha=1/14, min_periods=14).mean()
    df['Trend_H1'] = (df['EMA_20'] - df['EMA_50']) / df['ATR']
    df['Trend_H4'] = (df['Close'] - df['EMA_200']) / df['ATR']
    df['Body'] = (df['Close'] - df['Open']) / df['ATR']
    df['Upper_Wick'] = (df['High'] - df[['Open', 'Close']].max(axis=1)) / df['ATR']
    df['Lower_Wick'] = (df[['Open', 'Close']].min(axis=1) - df['Low']) / df['ATR']
    df['Mom_3'] = (df['Close'] - df['Close'].shift(3)) / df['ATR']
    df['Hour'] = df.index.hour
    return df

def process_commands(state):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates?offset={state['last_update_id'] + 1}"
    res = requests.get(url).json()
    force_scan = False
    for item in res.get("result", []):
        state["last_update_id"] = item["update_id"]
        text = item.get("message", {}).get("text", "").strip()
        if text.startswith("/balance"):
            try:
                bal = float(text.split()[1])
                state["balance"] = bal
                state["loss_streak"] = 0
                state["pending_loss"] = 0.0
                acc_type = "Cent Account" if bal < 20 else "Standard Account"
                send_tg(f"💰 ব্যালেন্স আপডেট হয়েছে: <b>${bal:.2f}</b>\nসাজেস্টেড অ্যাকাউন্ট: <b>{acc_type}</b>")
            except:
                send_tg("⚠️ সঠিক নিয়মে লিখুন: <code>/balance 10</code>")
        elif text == "/loss":
            base_risk = state["balance"] * 0.05
            lost_amt = round(base_risk * (1.6 ** state["loss_streak"]), 2)
            state["balance"] = max(0.1, round(state["balance"] - lost_amt, 2))
            state["pending_loss"] += lost_amt
            state["loss_streak"] = min(2, state["loss_streak"] + 1)
            send_tg(f"📉 লস রেকর্ড হয়েছে (-${lost_amt}). নতুন ব্যালেন্স: <b>${state['balance']:.2f}</b>\nপরের ট্রেডে রিকভারি রিস্ক সেট করা হয়েছে।")
        elif text == "/win":
            base_risk = state["balance"] * 0.05
            won_amt = round(base_risk * (1.6 ** state["loss_streak"]) * 1.8, 2)
            state["balance"] = round(state["balance"] + won_amt, 2)
            state["loss_streak"] = 0
            state["pending_loss"] = 0.0
            send_tg(f"🎉 প্রফিট রেকর্ড হয়েছে (+${won_amt})!\nনতুন ব্যালেন্স: <b>${state['balance']:.2f}</b>। রিস্ক রিসেট হয়েছে।")
        elif text == "/scan":
            force_scan = True
    return state, force_scan

def calculate_lot(balance, risk_usd, sl_distance, pair):
    is_cent = balance < 20
    if "JPY" in pair:
        pip_val = 0.09 if is_cent else 9.0
        pips = sl_distance * 100
    else:
        pip_val = 0.01 if is_cent else 1.0
        pips = sl_distance * 10
    lot = round(risk_usd / max(1, (pips * pip_val)), 2)
    lot = max(0.01, lot)
    return f"{lot} Cent Lot" if is_cent else f"{lot} Standard Lot"

def run_bot():
    state = load_state()
    state, force_scan = process_commands(state)
    
    saved = joblib.load("mukisoft_smart_models.pkl")
    models = saved["models"]
    features = saved["features"]
    thresh = saved["threshold"]
    
    base_risk = state["balance"] * 0.05
    risk_usd = round(base_risk * (1.6 ** state["loss_streak"]), 2)
    
    signals = []
    for name, ticker in PAIRS.items():
        raw = yf.download(ticker, period="1mo", interval="1h", progress=False)
        df = build_features(raw).dropna()
        latest = df.iloc[-1:]
        prob = models[name].predict_proba(latest[features])[0]
        
        price = latest['Close'].values[0]
        atr = latest['ATR'].values[0]
        dec = 2 if "XAU" in name else 3
        sl_dist = 1.2 * atr
        lot_str = calculate_lot(state["balance"], risk_usd, sl_dist, name)
        
        if prob[1] >= thresh:
            sl, tp = round(price - sl_dist, dec), round(price + (2.2 * atr), dec)
            signals.append(
                f"🟢 <b>BUY {name}</b> ({round(prob[1]*100,1)}%)\n"
                f"• Entry: <code>{round(price, dec)}</code> | SL: <code>{sl}</code> | TP: <code>{tp}</code>\n"
                f"• 💰 ব্যালেন্স: ${state['balance']} | রিস্ক: <b>${risk_usd}</b>\n"
                f"• 📊 লট সাইজ: <b>{lot_str}</b>"
            )
        elif prob[0] >= thresh:
            sl, tp = round(price + sl_dist, dec), round(price - (2.2 * atr), dec)
            signals.append(
                f"🔴 <b>SELL {name}</b> ({round(prob[0]*100,1)}%)\n"
                f"• Entry: <code>{round(price, dec)}</code> | SL: <code>{sl}</code> | TP: <code>{tp}</code>\n"
                f"• 💰 ব্যালেন্স: ${state['balance']} | রিস্ক: <b>${risk_usd}</b>\n"
                f"• 📊 লট সাইজ: <b>{lot_str}</b>"
            )
            
    if signals:
        msg = "🚀 <b>MukiSoft AI Smart Signal</b>\n\n" + "\n\n".join(signals) + "\n\nট্রেড শেষে লিখুন: /win অথবা /loss"
        send_tg(msg)
    elif force_scan:
        send_tg(f"⏳ এখন কোনো হাই-কনফিডেন্স সিগন্যাল নেই। বর্তমান ব্যালেন্স: <b>${state['balance']}</b>")
        
    save_state(state)

if __name__ == "__main__":
    run_bot()
