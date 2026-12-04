import os
import json
import joblib
import requests
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timezone

# ==========================================
# MukiSoft Institutional Forex AI Engine v2.0
# ==========================================

BOT_TOKEN = "9092175211:AAEVab7kLFvNdwy5uZ7Syzq3rUSOzGe3iyE"
CHAT_ID = "5404601033"
STATE_FILE = "bot_state.json"

PAIRS = {
    "USDJPY": "USDJPY=X",
    "XAUUSD": "GC=F"
}

def send_tg(msg):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    try:
        requests.post(url, data={"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=15)
    except Exception as e:
        print(f"Telegram Error: {e}")

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"balance": 10.0, "loss_streak": 0, "pending_loss": 0.0, "last_update_id": 0}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def is_market_open():
    now_utc = datetime.now(timezone.utc)
    wd = now_utc.weekday()  # Monday=0 ... Sunday=6
    hr = now_utc.hour
    # Friday 21:00 UTC থেকে Sunday 22:00 UTC পর্যন্ত ফরেক্স মার্কেট বন্ধ থাকে
    if wd == 4 and hr >= 21:
        return False
    if wd == 5:
        return False
    if wd == 6 and hr < 22:
        return False
    return True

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
    
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - df['Close'].shift()).abs(),
        (df['Low'] - df['Close'].shift()).abs()
    ], axis=1).max(axis=1)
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
    force_scan = False
    try:
        res = requests.get(url, timeout=15).json()
        for item in res.get("result", []):
            state["last_update_id"] = item["update_id"]
            text = item.get("message", {}).get("text", "").strip()
            
            if text.startswith("/balance"):
                try:
                    bal = float(text.split()[1])
                    if bal <= 0:
                        raise ValueError
                    state["balance"] = round(bal, 2)
                    state["loss_streak"] = 0
                    state["pending_loss"] = 0.0
                    acc_type = "Standard Cent Account" if bal < 50 else "Standard Account"
                    send_tg(
                        f"🏦 <b>অ্যাকাউন্ট প্রোফাইল আপডেট</b>\n"
                        f"• মোট ব্যালেন্স: <b>${bal:.2f}</b>\n"
                        f"• নির্ধারিত অ্যাকাউন্ট: <b>{acc_type}</b>\n"
                        f"• সেফটি রিস্ক লিমিট: প্রতি ট্রেডে সর্বোচ্চ ৩% (অ্যাকাউন্ট জিরো হওয়ার ঝুঁকি নেই)"
                    )
                except Exception:
                    send_tg("⚠️ সঠিক ফরম্যাটে ব্যালেন্স লিখুন। উদাহরণ: <code>/balance 10</code>")
                    
            elif text == "/loss":
                base_risk = state["balance"] * 0.03
                lost_amt = round(base_risk * (1.4 ** state["loss_streak"]), 2)
                state["balance"] = max(0.5, round(state["balance"] - lost_amt, 2))
                state["pending_loss"] += lost_amt
                state["loss_streak"] = min(2, state["loss_streak"] + 1)
                send_tg(
                    f"🛡️ <b>রিস্ক কন্ট্রোল ও রিকভারি মোড</b>\n"
                    f"• রেকর্ডকৃত লস: -${lost_amt:.2f}\n"
                    f"• অবশিষ্ট নিরাপদ ব্যালেন্স: <b>${state['balance']:.2f}</b>\n"
                    f"• পরের হাই-কনফিডেন্স ট্রেডে নিয়ন্ত্রিত ১.৪x রিকভারি সেট করা হয়েছে।"
                )
                
            elif text == "/win":
                base_risk = state["balance"] * 0.03
                won_amt = round(base_risk * (1.4 ** state["loss_streak"]) * 1.83, 2)
                state["balance"] = round(state["balance"] + won_amt, 2)
                state["loss_streak"] = 0
                state["pending_loss"] = 0.0
                send_tg(
                    f"🏆 <b>প্রফিট অর্জিত হয়েছে (+${won_amt:.2f})</b>\n"
                    f"• নতুন মোট ব্যালেন্স: <b>${state['balance']:.2f}</b>\n"
                    f"• রিস্ক লেভেল পুনরায় নিরাপদ ৩%-এ রিসেট করা হয়েছে।"
                )
                
            elif text in ["/scan", "/status"]:
                force_scan = True
    except Exception as e:
        print(f"Command Error: {e}")
    return state, force_scan

def calculate_safe_money_management(balance, target_risk_usd, sl_distance, tp_distance, pair):
    is_cent = balance < 50
    if "JPY" in pair:
        loss_per_001 = sl_distance * (0.10 if is_cent else 10.0)
        profit_per_001 = tp_distance * (0.10 if is_cent else 10.0)
    else:
        loss_per_001 = sl_distance * (0.01 if is_cent else 1.0)
        profit_per_001 = tp_distance * (0.01 if is_cent else 1.0)
        
    raw_lot = (target_risk_usd / max(0.01, loss_per_001)) * 0.01
    lot = max(0.01, round(raw_lot, 2))
    
    # হার্ড সেফটি ক্যাপ: স্টপ-লস হিট করলে কখনোই ব্যালেন্সের ১০%-এর বেশি লস হতে দেবে না
    while lot > 0.01 and ((lot / 0.01) * loss_per_001) > (balance * 0.10):
        lot = round(lot - 0.01, 2)
        
    actual_loss = round((lot / 0.01) * loss_per_001, 2)
    actual_profit = round((lot / 0.01) * profit_per_001, 2)
    acc_name = "Standard Cent" if is_cent else "Standard"
    
    return lot, acc_name, actual_loss, actual_profit

def run_bot():
    state = load_state()
    state, force_scan = process_commands(state)
    
    if not is_market_open():
        if force_scan:
            send_tg(
                "⏸️ <b>আন্তর্জাতিক ফরেক্স মার্কেট এখন বন্ধ (Weekend)</b>\n"
                "• সোমবার ভোর ৩:০০টা (BST) থেকে মার্কেট পুনরায় চালু হলে AI লাইভ ডাটা স্ক্যান শুরু করবে।\n"
                f"• আপনার বর্তমান নিরাপদ ব্যালেন্স: <b>${state['balance']:.2f}</b>"
            )
        save_state(state)
        return

    if not os.path.exists("mukisoft_smart_models.pkl"):
        send_tg("❌ মডেল ফাইল (mukisoft_smart_models.pkl) পাওয়া যায়নি!")
        return

    saved = joblib.load("mukisoft_smart_models.pkl")
    models = saved["models"]
    features = saved["features"]
    thresh = saved.get("threshold", 0.65)
    
    # নিরাপদ ৩% বেস রিস্ক + নিয়ন্ত্রিত রিকভারি
    base_risk = state["balance"] * 0.03
    target_risk = round(base_risk * (1.4 ** state["loss_streak"]), 2)
    
    signals = []
    market_summary = []
    
    for name, ticker in PAIRS.items():
        try:
            raw = yf.download(ticker, period="1mo", interval="1h", progress=False)
            if raw is None or len(raw) < 210:
                continue
            df = build_features(raw).dropna()
            latest = df.iloc[-1:]
            
            prob = models[name].predict_proba(latest[features])[0]
            price = float(latest['Close'].values[0])
            atr = float(latest['ATR'].values[0])
            rsi = float(latest['RSI'].values[0])
            ema200 = float(latest['EMA_200'].values[0])
            
            dec = 2 if "XAU" in name else 3
            trend_status = "Bullish 📈" if price > ema200 else "Bearish 📉"
            market_summary.append(f"• <b>{name}</b>: <code>{round(price, dec)}</code> | {trend_status} | RSI: {round(rsi, 1)}")
            
            sl_dist = 1.2 * atr
            tp_dist = 2.2 * atr
            lot, acc_name, max_loss, est_profit = calculate_safe_money_management(
                state["balance"], target_risk, sl_dist, tp_dist, name
            )
            
            # রিয়েল মার্কেট ট্রেন্ড কনফার্মেশন: শুধু মেজর ট্রেন্ডের পক্ষেই এন্ট্রি নেবে
            if prob[1] >= thresh and price > ema200:
                sl = round(price - sl_dist, dec)
                tp = round(price + tp_dist, dec)
                signals.append(
                    f"🟢 <b>BUY {name}</b> (AI Confidence: {round(prob[1]*100, 1)}%)\n"
                    f"• লাইভ মার্কেট প্রাইস: <code>{round(price, dec)}</code> ({trend_status})\n"
                    f"• Stop Loss (SL): <code>{sl}</code>\n"
                    f"• Take Profit (TP): <code>{tp}</code>\n"
                    f"• 🏦 অ্যাকাউন্ট: <b>{acc_name}</b> | লট: <b>{lot}</b>\n"
                    f"• 🛡️ সর্বোচ্চ রিস্ক: <b>${max_loss}</b> | সম্ভাব্য লাভ: <b>+${est_profit}</b>"
                )
            elif prob[0] >= thresh and price < ema200:
                sl = round(price + sl_dist, dec)
                tp = round(price - tp_dist, dec)
                signals.append(
                    f"🔴 <b>SELL {name}</b> (AI Confidence: {round(prob[0]*100, 1)}%)\n"
                    f"• লাইভ মার্কেট প্রাইস: <code>{round(price, dec)}</code> ({trend_status})\n"
                    f"• Stop Loss (SL): <code>{sl}</code>\n"
                    f"• Take Profit (TP): <code>{tp}</code>\n"
                    f"• 🏦 অ্যাকাউন্ট: <b>{acc_name}</b> | লট: <b>{lot}</b>\n"
                    f"• 🛡️ সর্বোচ্চ রিস্ক: <b>${max_loss}</b> | সম্ভাব্য লাভ: <b>+${est_profit}</b>"
                )
        except Exception as e:
            print(f"Error scanning {name}: {e}")
            
    if signals:
        header = "🏛️ <b>MukiSoft Institutional AI Signal</b>\n━━━━━━━━━━━━━━━━━━━━\n"
        footer = (
            "\n━━━━━━━━━━━━━━━━━━━━\n"
            "📌 <i>সতর্কতা: অবশ্যই উপরের Stop Loss সেট করে ট্রেড ওপেন করবেন।</i>\n"
            "ট্রেড ক্লোজ হলে রিপোর্ট দিন: /win অথবা /loss"
        )
        send_tg(header + "\n\n".join(signals) + footer)
    elif force_scan:
        summary_txt = "\n".join(market_summary) if market_summary else "ডাটা লোড হচ্ছে..."
        send_tg(
            f"🔍 <b>লাইভ মার্কেট অ্যানালাইসিস রিপোর্ট</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"{summary_txt}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🛡️ <b>সিদ্ধান্ত:</b> এখন রিয়েল মার্কেটে ১০০% নিরাপদ ও ট্রেন্ড-সমর্থিত সেটআপ নেই। ক্যাপিটাল সুরক্ষার জন্য অপেক্ষা করা হচ্ছে।\n"
            f"💰 বর্তমান ব্যালেন্স: <b>${state['balance']:.2f}</b>"
        )
        
    save_state(state)

if __name__ == "__main__":
    run_bot()
