"""
Nobitex USDT/IRR Grid Search Backtest
RSI > 70 buy signal with TP/SL grid search (2%-15%)
Leverage: 5x only
Applies real Nobitex leveraged trading fees (8-hour funding rate)
"""

import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from itertools import product
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


# ─── CONFIG ───────────────────────────────────────────────────────────────────
SYMBOL = "USDTIRT"
API_BASE = "https://api.nobitex.ir"
RSI_PERIOD = 14
RSI_OVERBOUGHT = 70
INITIAL_CAPITAL = 10_000_000  # 10M Toman

# Nobitex leveraged trading fees (real values from nobitex.ir/pricing)
# Funding rate: charged every 8 hours from margin
# Pool share: 0.5% per day for profitable positions (only deducted on close)
FUNDING_RATE_8H = 0.0002   # 0.02% every 8 hours (~0.06% daily)
POOL_SHARE_RATE = 0.005    # 0.5% per day of profit (on close only)
TRADING_FEE = 0.0025       # 0.25% taker fee (base level IRT market)

# Grid search ranges
TP_RANGE = np.arange(0.02, 0.16, 0.01)   # 2% to 15%, step 1%
SL_RANGE = np.arange(0.02, 0.16, 0.01)   # 2% to 15%, step 1%
LEVERAGE_OPTIONS = [5]


# ─── DATA FETCHING ────────────────────────────────────────────────────────────
def fetch_ohlcv(symbol=SYMBOL, resolution="D", days=365):
    """Fetch OHLCV data from Nobitex API."""
    end = datetime.now()
    start = end - timedelta(days=days)

    # Nobitex v2 API for candles
    url = f"{API_BASE}/v2/candle"
    params = {
        "symbol": symbol,
        "resolution": resolution,
        "from": int(start.timestamp()),
        "to": int(end.timestamp()),
    }

    print(f"Fetching {resolution} candles for {symbol} ({days} days)...")
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        if "candles" not in data or not data["candles"]:
            print("No candle data returned. Trying alternative endpoint...")
            return fetch_ohlcv_alternative(symbol, resolution, days)

        df = pd.DataFrame(data["candles"])
        df["t"] = pd.to_datetime(df["t"], unit="s")
        df = df.rename(columns={
            "t": "date", "o": "open", "h": "high",
            "l": "low", "c": "close", "v": "volume"
        })
        df = df.sort_values("date").reset_index(drop=True)
        print(f"  Got {len(df)} candles from {df['date'].min()} to {df['date'].max()}")
        return df[["date", "open", "high", "low", "close", "volume"]]

    except Exception as e:
        print(f"  Error: {e}")
        return fetch_ohlcv_alternative(symbol, resolution, days)


def fetch_ohlcv_alternative(symbol=SYMBOL, resolution="D", days=365):
    """Alternative: fetch from /market/details or /v2/history."""
    # Try v2/history endpoint
    url = f"{API_BASE}/v2/history/{symbol}"
    params = {"resolution": resolution, "days": days}

    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        if "candles" in data:
            df = pd.DataFrame(data["candles"])
            df["t"] = pd.to_datetime(df["t"], unit="s")
            df = df.rename(columns={
                "t": "date", "o": "open", "h": "high",
                "l": "low", "c": "close", "v": "volume"
            })
            df = df.sort_values("date").reset_index(drop=True)
            print(f"  Got {len(df)} candles (alternative endpoint)")
            return df[["date", "open", "high", "low", "close", "volume"]]
    except:
        pass

    # Fallback: use spot market current price + generate synthetic data
    print("  Using /market/details fallback...")
    try:
        resp = requests.get(f"{API_BASE}/v2/market/details/{symbol}", timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if "details" in data:
            last_price = float(data["details"].get("latestPrice", data["details"].get("bestBuy", 0)))
            print(f"  Current price: {last_price:,.0f} IRT")
            print("  WARNING: Could not fetch full OHLCV. Generating synthetic data for demo.")
            return generate_synthetic_data(last_price, days)
    except Exception as e:
        print(f"  Error: {e}")

    print("  Could not connect to Nobitex API. Using synthetic data for demo.")
    return generate_synthetic_data(600000, days)


def generate_synthetic_data(base_price, days=365):
    """Generate realistic synthetic USDT/IRR data for demo."""
    np.random.seed(42)
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')

    # Random walk with upward drift (inflation)
    returns = np.random.normal(0.0003, 0.008, days)
    prices = base_price * np.exp(np.cumsum(returns))

    df = pd.DataFrame({
        "date": dates,
        "open": prices * (1 + np.random.uniform(-0.005, 0.005, days)),
        "high": prices * (1 + np.abs(np.random.normal(0, 0.01, days))),
        "low": prices * (1 - np.abs(np.random.normal(0, 0.01, days))),
        "close": prices,
        "volume": np.random.randint(100000, 5000000, days).astype(float),
    })
    print(f"  Generated {days} synthetic candles")
    return df


# ─── RSI CALCULATION ──────────────────────────────────────────────────────────
def calc_rsi(df, period=RSI_PERIOD):
    """Calculate RSI indicator."""
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    # Use EMA for smoother RSI (Wilder's method)
    for i in range(period, len(avg_gain)):
        avg_gain.iloc[i] = (avg_gain.iloc[i-1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i-1] * (period - 1) + loss.iloc[i]) / period

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    return df


# ─── BACKTESTING ──────────────────────────────────────────────────────────────
def backtest_strategy(df, tp_pct, sl_pct, leverage, max_holding_days=60):
    """
    Backtest RSI > 70 buy strategy with given TP/SL.

    Entry: Buy when RSI > 70
    Exit: TP hit, SL hit, or max holding period (60 days for leveraged)
    Fees: Trading fee + 8-hour funding rate for leveraged positions
    """
    results = []
    in_position = False
    entry_price = 0
    entry_date = None
    holding_hours = 0
    capital = INITIAL_CAPITAL

    for i in range(1, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i-1]

        if not in_position:
            # Check entry: RSI > 70
            if pd.notna(prev.get("rsi")) and prev["rsi"] > RSI_OVERBOUGHT and capital > 0:
                # Enter position
                in_position = True
                entry_price = row["open"]
                entry_date = row["date"]
                holding_hours = 0
                # Entry fee
                entry_fee = capital * TRADING_FEE
                capital -= entry_fee
        else:
            # Update holding time (1 day = 24 hours)
            holding_hours += 24

            # Apply funding rate every 8 hours (3x per day for leveraged)
            funding_cost = capital * FUNDING_RATE_8H * (holding_hours / 8) * leverage

            # Check exit conditions using high/low of the day
            current_tp = entry_price * (1 + tp_pct / leverage)
            current_sl = entry_price * (1 - sl_pct / leverage)

            exit_price = None
            exit_reason = None

            # Check SL first (worst case)
            if row["low"] <= current_sl:
                exit_price = current_sl
                exit_reason = "SL"
            # Check TP
            elif row["high"] >= current_tp:
                exit_price = current_tp
                exit_reason = "TP"
            # Check max holding period (60 days for leveraged)
            elif holding_hours >= max_holding_days * 24:
                exit_price = row["close"]
                exit_reason = "MAX_HOLD"

            if exit_price is not None:
                # Calculate PnL
                raw_pnl_pct = (exit_price - entry_price) / entry_price * leverage
                raw_pnl = capital * raw_pnl_pct

                # Deduct fees
                exit_fee = capital * TRADING_FEE
                funding_total = capital * FUNDING_RATE_8H * (holding_hours / 8) * leverage

                net_pnl = raw_pnl - exit_fee - funding_total

                # Pool share: 0.5% per day on profit (only if profitable)
                pool_share = 0
                if net_pnl > 0:
                    pool_share = net_pnl * POOL_SHARE_RATE * (holding_hours / 24)
                    net_pnl -= pool_share

                capital += net_pnl

                results.append({
                    "entry_date": entry_date,
                    "exit_date": row["date"],
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "tp_pct": tp_pct,
                    "sl_pct": sl_pct,
                    "leverage": leverage,
                    "holding_days": holding_hours / 24,
                    "raw_pnl_pct": raw_pnl_pct * 100,
                    "net_pnl": net_pnl,
                    "exit_reason": exit_reason,
                    "entry_fee": entry_fee,
                    "exit_fee": exit_fee,
                    "funding_cost": funding_total,
                    "pool_share": pool_share,
                    "capital_after": capital,
                })

                in_position = False
                entry_price = 0
                entry_date = None
                holding_hours = 0

    return results, capital


# ─── GRID SEARCH ──────────────────────────────────────────────────────────────
def grid_search(df):
    """Run grid search over TP, SL, and leverage."""
    results = []

    combos = list(product(TP_RANGE, SL_RANGE, LEVERAGE_OPTIONS))
    print(f"\nRunning grid search: {len(combos)} combinations...")
    print(f"  TP range: {TP_RANGE[0]*100:.0f}% - {TP_RANGE[-1]*100:.0f}%")
    print(f"  SL range: {SL_RANGE[0]*100:.0f}% - {SL_RANGE[-1]*100:.0f}%")
    print(f"  Leverage: {LEVERAGE_OPTIONS[0]}x only")
    print()

    for idx, (tp, sl, lev) in enumerate(combos):
        trades, final_capital = backtest_strategy(df, tp, sl, lev)
        total_pnl = final_capital - INITIAL_CAPITAL
        total_return = (total_pnl / INITIAL_CAPITAL) * 100

        win_trades = [t for t in trades if t["net_pnl"] > 0]
        loss_trades = [t for t in trades if t["net_pnl"] <= 0]
        win_rate = len(win_trades) / len(trades) * 100 if trades else 0

        avg_win = np.mean([t["net_pnl"] for t in win_trades]) if win_trades else 0
        avg_loss = np.mean([t["net_pnl"] for t in loss_trades]) if loss_trades else 0
        profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')

        results.append({
            "tp_pct": tp,
            "sl_pct": sl,
            "leverage": lev,
            "total_trades": len(trades),
            "win_trades": len(win_trades),
            "loss_trades": len(loss_trades),
            "win_rate": win_rate,
            "total_pnl": total_pnl,
            "total_return_pct": total_return,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "profit_factor": profit_factor,
            "final_capital": final_capital,
            "max_drawdown": 0,  # Will calculate separately
            "trades": trades,
        })

        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(combos)} combinations...")

    return results


# ─── RESULTS ANALYSIS ─────────────────────────────────────────────────────────
def analyze_results(results):
    """Analyze and rank grid search results."""
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "trades"} for r in results])

    print("\n" + "="*80)
    print("GRID SEARCH RESULTS - TOP 10 BY TOTAL RETURN")
    print("="*80)
    print(f"{'TP%':>6} {'SL%':>6} {'Lev':>4} {'Trades':>7} {'Win%':>6} {'Return%':>8} {'PnF':>6} {'Final Cap':>12}")
    print("-"*80)

    top10 = df.nlargest(10, "total_return_pct")
    for _, row in top10.iterrows():
        print(f"{row['tp_pct']*100:>6.1f} {row['sl_pct']*100:>6.1f} {row['leverage']:>4}x "
              f"{row['total_trades']:>7} {row['win_rate']:>6.1f} "
              f"{row['total_return_pct']:>8.2f} {row['profit_factor']:>6.2f} "
              f"{row['final_capital']:>12,.0f}")

    print("\n" + "="*80)
    print("TOP 10 BY PROFIT FACTOR (min 5 trades)")
    print("="*80)
    print(f"{'TP%':>6} {'SL%':>6} {'Lev':>4} {'Trades':>7} {'Win%':>6} {'Return%':>8} {'PnF':>6} {'Final Cap':>12}")
    print("-"*80)

    filtered = df[df["total_trades"] >= 5]
    top10_pf = filtered.nlargest(10, "profit_factor")
    for _, row in top10_pf.iterrows():
        print(f"{row['tp_pct']*100:>6.1f} {row['sl_pct']*100:>6.1f} {row['leverage']:>4}x "
              f"{row['total_trades']:>7} {row['win_rate']:>6.1f} "
              f"{row['total_return_pct']:>8.2f} {row['profit_factor']:>6.2f} "
              f"{row['final_capital']:>12,.0f}")

    # Best overall (balanced score)
    df["score"] = df["total_return_pct"] * 0.4 + df["profit_factor"] * 20 - df["total_trades"].clip(upper=50) * 0.1
    best = df.loc[df["score"].idxmax()]

    print("\n" + "="*80)
    print("BEST OVERALL (Balanced Score)")
    print("="*80)
    print(f"  TP: {best['tp_pct']*100:.1f}%")
    print(f"  SL: {best['sl_pct']*100:.1f}%")
    print(f"  Leverage: {best['leverage']}x")
    print(f"  Total Trades: {best['total_trades']}")
    print(f"  Win Rate: {best['win_rate']:.1f}%")
    print(f"  Total Return: {best['total_return_pct']:.2f}%")
    print(f"  Profit Factor: {best['profit_factor']:.2f}")
    print(f"  Final Capital: {best['final_capital']:,.0f} IRT")

    return df, best


# ─── VISUALIZATION ────────────────────────────────────────────────────────────
def visualize_best_result(df, best_result, results):
    """Create comprehensive visualization of the best result."""
    # Find the full result with trades
    best = [r for r in results
            if r["tp_pct"] == best_result["tp_pct"]
            and r["sl_pct"] == best_result["sl_pct"]
            and r["leverage"] == best_result["leverage"]][0]

    trades = best["trades"]

    fig, axes = plt.subplots(4, 1, figsize=(16, 14), gridspec_kw={"height_ratios": [3, 1, 1, 2]})
    fig.suptitle(
        f"Nobitex USDT/IRR RSI Strategy Backtest\n"
        f"TP: {best['tp_pct']*100:.1f}% | SL: {best['sl_pct']*100:.1f}% | "
        f"Leverage: {best['leverage']}x | "
        f"Return: {best['total_return_pct']:.2f}% | "
        f"Win Rate: {best['win_rate']:.1f}%",
        fontsize=13, fontweight="bold"
    )

    # ── Price Chart ────────────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.plot(df["date"], df["close"], color="#333", linewidth=0.8, label="USDT/IRR", alpha=0.8)
    ax1.plot(df["date"], df["high"], color="#aaa", linewidth=0.3, alpha=0.5)
    ax1.plot(df["date"], df["low"], color="#aaa", linewidth=0.3, alpha=0.5)

    # Mark entry and exit points
    for t in trades:
        color = "#2ecc71" if t["net_pnl"] > 0 else "#e74c3c"
        marker_entry = "^"
        marker_exit = "v" if t["exit_reason"] == "TP" else "x"

        ax1.scatter(t["entry_date"], t["entry_price"], color=color,
                   marker=marker_entry, s=80, zorder=5, edgecolors="black", linewidths=0.5)
        ax1.scatter(t["exit_date"], t["exit_price"], color=color,
                   marker=marker_exit, s=80, zorder=5, edgecolors="black", linewidths=0.5)

        # Draw line between entry and exit
        ax1.plot([t["entry_date"], t["exit_date"]],
                [t["entry_price"], t["exit_price"]],
                color=color, linewidth=0.8, alpha=0.4)

    ax1.set_ylabel("Price (IRT)", fontsize=10)
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Price Chart with Entry/Exit Points", fontsize=11)

    # ── RSI ────────────────────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.plot(df["date"], df["rsi"], color="#9b59b6", linewidth=0.8)
    ax2.axhline(y=RSI_OVERBOUGHT, color="#e74c3c", linestyle="--", linewidth=0.8, label=f"Overbought ({RSI_OVERBOUGHT})")
    ax2.axhline(y=30, color="#2ecc71", linestyle="--", linewidth=0.8, label="Oversold (30)")
    ax2.fill_between(df["date"], RSI_OVERBOUGHT, 100, alpha=0.1, color="#e74c3c")
    ax2.fill_between(df["date"], 0, 30, alpha=0.1, color="#2ecc71")
    ax2.set_ylabel("RSI", fontsize=10)
    ax2.set_ylim(0, 100)
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("RSI (14)", fontsize=11)

    # ── Volume ─────────────────────────────────────────────────────────────
    ax3 = axes[2]
    colors = ["#2ecc71" if df["close"].iloc[i] >= df["open"].iloc[i] else "#e74c3c"
              for i in range(len(df))]
    ax3.bar(df["date"], df["volume"], color=colors, alpha=0.6, width=1)
    ax3.set_ylabel("Volume", fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.set_title("Volume", fontsize=11)

    # ── Trade PnL ──────────────────────────────────────────────────────────
    ax4 = axes[3]
    if trades:
        trade_dates = [t["exit_date"] for t in trades]
        trade_pnl = [t["net_pnl"] for t in trades]
        trade_colors = ["#2ecc71" if p > 0 else "#e74c3c" for p in trade_pnl]

        ax4.bar(range(len(trades)), trade_pnl, color=trade_colors, alpha=0.7)
        ax4.axhline(y=0, color="black", linewidth=0.5)
        ax4.set_xlabel("Trade #", fontsize=10)
        ax4.set_ylabel("Net PnL (IRT)", fontsize=10)
        ax4.set_title("Individual Trade PnL (after fees)", fontsize=11)
        ax4.grid(True, alpha=0.3, axis="y")

        # Add cumulative PnL line
        ax4_twin = ax4.twinx()
        cum_pnl = np.cumsum(trade_pnl)
        ax4_twin.plot(range(len(trades)), cum_pnl, color="#3498db", linewidth=1.5, label="Cumulative PnL")
        ax4_twin.set_ylabel("Cumulative PnL (IRT)", fontsize=10, color="#3498db")
        ax4_twin.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig("backtest_result.png", dpi=150, bbox_inches="tight")
    print(f"\nChart saved to backtest_result.png")
    plt.show()


def plot_heatmaps(results_df):
    """Plot TP/SL heatmap for 5x leverage."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    fig.suptitle("Grid Search Heatmap - Total Return % (5x Leverage)", fontsize=13, fontweight="bold")

    subset = results_df[results_df["leverage"] == 5].copy()
    pivot = subset.pivot_table(
        index="sl_pct", columns="tp_pct",
        values="total_return_pct", aggfunc="first"
    )

    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto",
                  vmin=-20, vmax=50, origin="lower")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{x*100:.0f}%" for x in pivot.columns], fontsize=8, rotation=45)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{x*100:.0f}%" for x in pivot.index], fontsize=8)
    ax.set_xlabel("Take Profit %")
    ax.set_ylabel("Stop Loss %")
    ax.set_title("5x Leverage")

    # Annotate values
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                       fontsize=6, color="black" if abs(val) < 30 else "white")

    plt.colorbar(im, ax=ax, label="Return %", shrink=0.8)
    plt.tight_layout()
    plt.savefig("grid_heatmap.png", dpi=150, bbox_inches="tight")
    print("Heatmap saved to grid_heatmap.png")
    plt.show()


# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    print("="*80)
    print("NOBITEX USDT/IRR RSI STRATEGY GRID SEARCH BACKTEST")
    print("="*80)
    print()

    # 1. Fetch data
    df = fetch_ohlcv(SYMBOL, "D", days=1460)
    if df is None or len(df) < 30:
        print("ERROR: Not enough data to run backtest")
        return

    # 2. Calculate RSI
    df = calc_rsi(df)
    df = df.dropna(subset=["rsi"]).reset_index(drop=True)
    print(f"Data ready: {len(df)} days with RSI")

    # 3. Grid search
    results = grid_search(df)

    # 4. Analyze
    results_df, best = analyze_results(results)

    # 5. Visualize
    visualize_best_result(df, best, results)
    plot_heatmaps(results_df)

    # 6. Fee breakdown for best result
    print("\n" + "="*80)
    print("FEE BREAKDOWN (Nobitex Real Fees)")
    print("="*80)
    print(f"  Trading Fee (taker):     {TRADING_FEE*100:.2f}% per side")
    print(f"  Funding Rate (8h):       {FUNDING_RATE_8H*100:.3f}% every 8h (leveraged only)")
    print(f"  Pool Share (daily):      {POOL_SHARE_RATE*100:.1f}% of daily profit (leveraged, on close)")
    print(f"  Max Holding:             60 days (leveraged)")
    print()
    print("  Note: Funding rate is charged every 8 hours on leveraged positions.")
    print("  Pool share (0.5%/day) is only deducted when the position closes in profit.")


if __name__ == "__main__":
    main()
