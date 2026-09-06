# Nobitex USDT/IRR RSI Strategy Backtest
# this strategy backtest lack too many critical things that in the time of doing this project i wasnt aware of . first if you use such an idea you probably lose money, second its kinda suffering from the overfiting problem yet as a starting project this lead me to undrestand too many other thing. thank you for your attention 

Grid search backtest for leveraged trading on [Nobitex](https://nobitex.ir) — Iran's largest cryptocurrency exchange.

## Strategy

- **Asset:** USDT/IRR (Tether priced in Iranian Toman)
- **Entry Signal:** RSI (14) crosses above 70 (overbought)
- **Position:** Long only
- **Leverage:** 5x
- **Take Profit:** 2% to 15% (grid search, 1% step)
- **Stop Loss:** 2% to 15% (grid search, 1% step)
- **Max Holding:** 60 days (Nobitex leveraged trading limit)

### Why Buy on RSI > 70?

In Iran's high-inflation economy, overbought conditions on USDT/IRR typically indicate sustained buying pressure rather than buyer exhaustion. The constant devaluation of the Toman means USDT tends to trend upward, making overbought signals a momentum indicator rather than a reversal signal.

## Nobitex Leveraged Trading Fees (معاملات تعهدی)

Real fee structure from [nobitex.ir/pricing](https://nobitex.ir/pricing):

| Fee Type | Rate |
|----------|------|
| Trading Fee (taker) | 0.25% per side |
| Funding Rate | 0.02% every 8 hours |
| Pool Share | 0.5% per day of profit (on close only) |
| Max Position Duration | 60 days (auto-renewed) |

> Funding rate is charged every 8 hours from the margin. Pool share is only deducted when the position closes in profit.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python nobitex_backtest.py
```

### What it does

1. Fetches USDT/IRR daily OHLCV data from Nobitex API (4 years)
2. Calculates RSI (14-period, Wilder's smoothing)
3. Runs grid search: 14 TP values x 14 SL values = **196 combinations**
4. Applies real Nobitex leveraged trading fees
5. Outputs top results ranked by return and profit factor
6. Generates visualizations

### Output Files

| File | Description |
|------|-------------|
| `backtest_result.png` | Price chart with RSI, entry/exit points, and trade PnL |
| `grid_heatmap.png` | TP/SL heatmap showing return % for each combination |

## Configuration

Edit the constants at the top of `nobitex_backtest.py`:

```python
SYMBOL = "USDTIRT"           # Trading pair
RSI_PERIOD = 14              # RSI lookback period
RSI_OVERBOUGHT = 70          # Entry threshold
INITIAL_CAPITAL = 10_000_000 # Starting capital (IRT)

# Nobitex fees
FUNDING_RATE_8H = 0.0002     # 0.02% every 8 hours
POOL_SHARE_RATE = 0.005      # 0.5% per day of profit
TRADING_FEE = 0.0025         # 0.25% taker fee

# Grid search
TP_RANGE = np.arange(0.02, 0.16, 0.01)  # 2%-15%
SL_RANGE = np.arange(0.02, 0.16, 0.01)  # 2%-15%
```

## API Notes

- Nobitex API requires requests from Iranian IPs
- If the API is unreachable, the script generates synthetic data for demo purposes
- For production use, you may need a Nobitex API key from [panel/profile/api-services](https://nobitex.ir/panel/profile/api-services/)

## Disclaimer

This is for educational and research purposes only. Trading leveraged products carries significant risk of loss. Past performance does not guarantee future results. Always do your own research before trading.

## License

MIT

![Screenshot](./backtest_result.png)
![Screenshot](./grid_heatmap.png)
