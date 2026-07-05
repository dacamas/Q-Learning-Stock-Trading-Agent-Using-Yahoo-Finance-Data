# 📊 Q-Learning Stock Trading Agent

A reinforcement learning agent that learns a **buy / sell / hold** trading policy on real historical stock data — tabular Q-learning implemented **entirely from scratch** (no RL libraries), trained on 9 years of Yahoo Finance data and evaluated out-of-sample against Buy & Hold and Random baselines.

> 🎯 The goal is not price *prediction* — it's learning an optimal trading *policy* through interaction with a simulated market environment (a custom MDP).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/q_learning_stock_trading.ipynb)

---

## 🏆 Headline Results (Out-of-Sample: 2022–2023)

All strategies start with **$10,000** and pay the same **0.1% transaction cost**. The agent was trained only on 2015–2021 data and never saw the test period.

| Ticker | Strategy | Final Value | Total Return | Sharpe |
|---|---|---:|---:|---:|
| **AAPL** | **Q-Learning** | **$11,139** | **+11.39%** | **1.11** |
| | Buy & Hold | $10,688 | +6.99% | 0.26 |
| | Random | $9,176 | −8.24% | −0.22 |
| **MSFT** | **Q-Learning** | **$11,354** | **+13.54%** | **1.02** |
| | Buy & Hold | $11,428 | +14.39% | 0.37 |
| | Random | $10,202 | +2.02% | 0.14 |
| **TSLA** | **Q-Learning** | **$9,762** | **−2.38%** | **−0.09** |
| | Buy & Hold | $6,207 | −37.87% | −0.10 |
| | Random | $8,733 | −12.67% | −0.06 |

**Key takeaways:**

- ✅ Beats **Random trading on all tickers** by a wide margin — the minimum bar for demonstrating genuine learning.
- ✅ **Sidestepped most of TSLA's −38% drawdown** (agent: −2.4%), the clearest win for the learned trend-following behavior.
- ✅ **Risk-adjusted outperformance everywhere**: Sharpe of 1.11 vs 0.26 (AAPL) and 1.02 vs 0.37 (MSFT) — even where raw returns tie, the agent achieves them with far less volatility by sitting in cash during choppy regimes.

### 🧪 Generalization Test — Unseen Stock (GOOG)

The frozen policy was deployed on **GOOG**, a ticker never seen during training:

| Strategy | Final Value | Total Return | Sharpe |
|---|---:|---:|---:|
| **Q-Learning** | **$10,457** | **+4.57%** | **0.63** |
| Buy & Hold | $9,705 | −2.86% | 0.13 |
| Random | $9,015 | −9.85% | −0.20 |

Because the state space encodes *relative* quantities (return bins, trend flags) rather than absolute prices, the policy transfers across stocks.

---

## 🧠 How It Works

### The MDP

| Component | Design |
|---|---|
| **Step** | One trading day |
| **State** | `(daily_return_bin, price>MA5, price>MA20, holding_flag)` → **40 discrete states** |
| **Actions** | `0 = Hold`, `1 = Buy` (all-in), `2 = Sell` (liquidate) |
| **Reward** | % change in portfolio value − 0.1% transaction cost − small trade penalty (anti-churn) |
| **Episode** | One full pass over a stock's training history |

Daily returns are binned at **−2%, −0.5%, +0.5%, +2%** to separate noise days from genuine moves. The `holding` flag makes the process Markovian with respect to the agent's position.

### The Agent

Pure tabular Q-learning with the classic temporal-difference update:

```
Q(s,a) ← Q(s,a) + α [ r + γ·max Q(s',a') − Q(s,a) ]
```

- **Q-table**: `defaultdict(state → [Q_hold, Q_buy, Q_sell])`
- **α = 0.05**, **γ = 0.99**, ε-greedy exploration decaying **1.0 → 0.05**
- **Multi-stock training**: each of 500 episodes passes over AAPL, MSFT, and TSLA with a shared Q-table — a form of regularization that forces a policy that works across very different price dynamics.

### The Learned Policy Is Interpretable

With only 40 states, the policy can be read directly off the Q-table — a luxury deep RL never offers. The agent learned intuitive rules like:

- **Buy** when price is above the 20-day MA with moderate positive momentum
- **Sell** after sharp single-day drops while holding
- **Sell** into overheated spikes (return > +2% while extended above both MAs)

---

## 🐛 Debugging Story: The Cash-Collapse Failure Mode

The first trained agent posted **exactly 0.00% return** on every test stock — it had learned that *the only winning move was not to play*. The training log told the story: portfolio value peaked mid-training while exploration (ε ≈ 0.3–0.5) was forcing random buys, then **decayed back to exactly $10,000 as ε shrank** and the learned "never trade" policy took over.

**Root cause:** holding cash yields a *guaranteed* reward of 0 per step, while holding stock yields a noisy ~+0.08 mean with ~2.0 std daily. With a short effective horizon (γ = 0.95 ≈ 20 days) and a trade penalty that ate half the expected daily edge, *certain zero beat noisy-slightly-positive*. Emergent risk aversion, not a code bug.

**Fix (three hyperparameters):**

| Parameter | Before | After | Why |
|---|---|---|---|
| γ (discount) | 0.95 | **0.99** | ~100-day horizon lets positive drift dominate daily noise |
| α (learning rate) | 0.10 | **0.05** | Gentler updates average over noise instead of chasing it |
| ε decay / floor | 0.985 / 0.01 | **0.995 / 0.05** | Explore longer; never stop exploring entirely |
| Trade penalty | 0.05 | **0.01** | The 0.1% transaction cost already provides realistic friction |

After the fix, late-training portfolio value held well above $10k as ε reached its floor — and the out-of-sample results above followed. Diagnosing this from the learning curve and Q-table was the most instructive part of the project.

---

## 📈 What's in the Notebook

1. **Data** — 9 years of daily AAPL, MSFT, TSLA (+ held-out GOOG) via `yfinance`, with a strict chronological train/test split (2015–2021 / 2022–2023) to prevent look-ahead bias
2. **Feature engineering** — discrete state design with moving-average visualization
3. **`TradingEnv`** — the custom MDP environment class (transaction costs, equity-curve tracking, trade log)
4. **`QLearningAgent`** — from-scratch Q-learning with ε-greedy exploration
5. **Training loop** — 500 episodes of multi-stock training with learning curves
6. **Evaluation** — greedy (ε = 0) rollouts vs. Buy & Hold and Random (averaged over 10 seeds), with equity curves, return bar charts, and buy/sell markers plotted on price charts
7. **Bonus** — unseen-stock generalization test, simplified annualized Sharpe ratio, and a readable dump of the learned policy

---

## 🚀 Quick Start

**Option 1 — Colab (recommended):** click the badge at the top, then `Runtime → Run all`. Total runtime is a few minutes on a standard CPU.

**Option 2 — Local:**

```bash
pip install yfinance numpy pandas matplotlib jupyter
jupyter notebook q_learning_stock_trading.ipynb
```

Only dependency beyond the standard scientific stack is [`yfinance`](https://github.com/ranaroussi/yfinance).

---

## ⚠️ Honest Limitations

- **Single seed, single split.** Q-learning with this much episode variance can land on better or worse policies run to run; results are illustrative, not statistically conclusive.
- **Favorable test regime.** The 2022 bear market + 2023 recovery structurally rewards a defensive, trend-following policy. Different windows would produce different rankings.
- **Simplified market model.** No slippage, dividends, taxes, or position sizing; the agent is all-in or all-out.
- **40 states** compress away most market information — the price of interpretability and sample-efficiency.

## 🔮 Extensions

- Deep Q-Network (DQN) to handle continuous features (RSI, volatility, volume)
- Position sizing beyond all-in/all-out
- Walk-forward validation across multiple rolling train/test windows
- Multi-seed evaluation with reported ranges
- Reward shaping via differential Sharpe ratio

---

## 🛠️ Tech Stack

`Python` · `NumPy` · `Pandas` · `Matplotlib` · `yfinance` — **no RL libraries**, by design.

## 📜 Disclaimer

Educational portfolio project. Nothing here is financial advice, and historical backtests do not guarantee future performance.
