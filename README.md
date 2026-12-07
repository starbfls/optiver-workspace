# Marvel · Optiver Trading Challenge

[简明中文](README.zh-CN.md) · [Marvel on Devpost](https://devpost.com/software/marvel-bpsalm) · [hackaTUM 2026 event page](https://hackatum26.devpost.com/)

Marvel is a team project from the **Optiver Research to trade challenge at hackaTUM 2026**. We built a Python trading system for eight stocks on Optibook, a simulated limit-order-book exchange. This workspace contains the strategy versions, trained models, recorded market data, and tools used for research, execution, and replay-based evaluation.

The challenge asked teams to study historical orders, trades, and order-book snapshots, estimate fair values, and trade against other teams and organizer bots. The universe was **AMD, AVGO, CRWV, MU, NBIS, NVDA, SNDK, and VRT**. Limit and immediate-or-cancel (IOC) orders were available, short selling was allowed, and positions were limited to ±100 lots per stock. After an organizer reset of positions and PnL, teams ran their algorithms in a **30-minute final round**. Judging considered PnL, the trading approach, risk, and originality. See the [challenge slides](HackaTUM%20November%202026.pdf), particularly pages 15–16 and 23.

**`trade_03.py` is the team-confirmed final competition version.** The directory also preserves `trade_04.py`, `trade_05.py`, and `trade_05_edit.py` as research and execution extensions. A higher file number does not identify the version submitted to the competition or a better-performing strategy.

## What we built

- **Market-data research.** Recorded books and public trades supported studies of short-horizon price relationships, order flow, and post-fill markouts. We identified and used three lead–lag relationships: **NVDA → SNDK, AVGO → NBIS, and MU → CRWV**. These were team research findings, not relationships supplied by the challenge.
- **Short-horizon prediction.** Per-stock models use order-book imbalance, microprice, trade flow, own-price moves, and cross-stock features. An online ridge component is blended with offline gradient-boosted trees where the model configuration enables them.
- **Two-horizon research.** The `trade_04` extension adds a slower mean-reversion layer for selected stocks. It produces target inventories, while the fast layer trades around those targets.
- **Execution and risk.** Forecasts become orders subject to liquidity, position capacity, and a shared message budget. The strategies include inventory exits, adaptive entry thresholds, model-health monitoring, and account risk modes.
- **Replay and diagnostics.** A local exchange simulator replays recorded books and trades to compare versions. Logs and audit outputs capture decisions, fills, markouts, position exposure, and drawdowns.

## Final competition strategy: `trade_03`

[`trade_03.py`](your_optiver_workspace/market_maker/trade_03.py) retains the ridge/GBDT model from `trade_23` and adds execution tuned to the price-update patterns observed in the recordings.

| Component | Final strategy |
|---|---|
| Main opportunity | Use leader moves to forecast a follower's remaining adjustment over roughly five seconds. Other stocks still have model signals and higher entry thresholds. |
| Entry | Convert the predicted move into a fair value and submit an IOC limit order when the edge over the opposite quote meets the threshold. |
| Event timing | Schedule wake-ups at fractional seconds 0.012, 0.250, 0.512, and 0.750. A 60 ms window after each whole or half second activates more aggressive settings. These are scheduling targets, not measured order-arrival guarantees. |
| Sizing | Increase target inventory with signal strength. Ordinary trades use a partial-liquidity cap; event settings permit larger sweeps. Actual orders remain subject to available depth and position capacity. |
| Exits | Passive exit quotes use a forecast multiplier of 1.75 plus inventory skew. Signal reversal, stop loss, or an aging position without supporting alpha can trigger IOC exits. Two-sided quoting is off by default. |
| Risk | Per-stock capacity checks, message limits, take cooldowns, adaptive thresholds, drawdown pauses, profit protection, and end-of-session risk modes. |

The preserved final configuration allows up to 100 lots on each follower and uses 30-lot signal steps on SNDK and CRWV. It also sets `core_pos={"NBIS": 50}`: a directional NBIS long core around which the fast layer trades. This is separate from the short-horizon signal. Actual competition behavior depends on the startup overrides used. To disable the core, use `--set 'core_pos={}'`; strategy exits relative to the core should not be assumed to leave the account completely flat.

The scheduler was designed to reach favorable follower quotes before they repriced. Recorded 0.2-second snapshots cannot fully validate the millisecond-scale stale-quote opportunities it targets.

## What the experiments showed

The saved baseline audit contains **29 sessions per variant**, with the same modeled impact setting of **0.5**:

| Saved audit variant | Total simulated PnL | Worst single-session drawdown |
|---|---:|---:|
| `03` snapshot | 4,098.7 | 131.0 |
| `trade_04` fast-plus-slow variant | 4,757.4 | 131.0 |

These figures summarize the existing [audit records](your_optiver_workspace/market_maker/trade_05_audit_results.jsonl). They are historical replay results, not final-round scores or a new replay of the current final file. Passive queueing, market impact, and update timing are approximations; full-session logs and official standings use different measurement conditions.

A reconciliation edit improved some replay slices and underperformed others. Order handling and profitability therefore need separate evaluation: changes to cancellation and inventory accounting can change which trades a strategy gets. Legacy comments retain other experimental results and should be read alongside the corresponding configuration and data.

## Where to start

| Area | Entry point |
|---|---|
| Final competition implementation | [`trade_03.py`](your_optiver_workspace/market_maker/trade_03.py) |
| Two-horizon signals and target inventory | [`trade_04.py`](your_optiver_workspace/market_maker/trade_04.py) |
| Training and historical replay | [`trade_23_train.py`](your_optiver_workspace/market_maker/trade_23_train.py) · [`trade_23_sim.py`](your_optiver_workspace/market_maker/trade_23_sim.py) |
| Execution revisions, audit, and tests | [`trade_05_edit.py`](your_optiver_workspace/market_maker/trade_05_edit.py) · [`trade_05_audit.py`](your_optiver_workspace/market_maker/trade_05_audit.py) · [`test_trade_05_edit.py`](your_optiver_workspace/market_maker/test_trade_05_edit.py) |
| Data capture and hedge research | [`market_recorder.py`](your_optiver_workspace/common/market_recorder.py) · [`hedge_model.py`](your_optiver_workspace/research/hedge_model.py) |
| Standalone position close-out | [`flatten.py`](your_optiver_workspace/market_maker/flatten.py) |

For a strategy discussion, start with `trade_03`. For research across different time scales, read `trade_04`. Use the saved audit to understand the assumptions behind comparisons.

### Strategy families

Files stay together in `market_maker/` because training, replay, and the bots import modules directly by name.

| Family | Files | Purpose |
|---|---|---|
| Basic and selective market making | [mm_bot.py](your_optiver_workspace/market_maker/mm_bot.py), [selective_mm.py](your_optiver_workspace/market_maker/selective_mm.py), [comp_mm.py](your_optiver_workspace/market_maker/comp_mm.py) | Microprice and inventory-skew quoting; selective sides and multi-stock scanning. |
| Hybrid market making | [comp_mm_hybrid.py](your_optiver_workspace/market_maker/comp_mm_hybrid.py) | Selective passive quotes, bounded IOC trading, risk gates, and optional inventory hedging. |
| Rule-based lead–lag | [leadlag_mm.py](your_optiver_workspace/market_maker/leadlag_mm.py), [mm_bot_15_40.py](your_optiver_workspace/market_maker/mm_bot_15_40.py) | Price-gap signals, live pair statistics, IOC entries, and inventory exits. The 15:40 version adds historical calibration and layered adaptive risk controls. |
| Long-only turnover | [target.py](your_optiver_workspace/market_maker/target.py) | A `comp_mm` branch with exits based on actual entry fills, profit/loss thresholds, and holding time. |
| Early ML baseline | [trade_22.py](your_optiver_workspace/market_maker/trade_22.py) | Multi-factor ridge models with offline priors and delayed-label online learning. |
| Ensemble baseline | [trade_23.py](your_optiver_workspace/market_maker/trade_23.py) | Ridge/GBDT predictions, separate follower thresholds, and signal-dependent sizing. |
| Larger-position execution | [trade_01.py](your_optiver_workspace/market_maker/trade_01.py), [trade_02.py](your_optiver_workspace/market_maker/trade_02.py) | Larger bets and profit protection; `trade_02` adds visible-liquidity participation limits and a sensitive preset. |
| Competition execution | [trade_03.py](your_optiver_workspace/market_maker/trade_03.py) | Clock-aligned events, event-window sweeps, and the preserved final configuration. |
| Fast-plus-slow research | [trade_04.py](your_optiver_workspace/market_maker/trade_04.py), [trade_05.py](your_optiver_workspace/market_maker/trade_05.py) | `trade_04` adds rolling-mean inventory targets for AMD/MU; `trade_05` lengthens fast-layer holding time from 15 to 60 seconds and increases slow-layer lots from 15 to 40. |
| Execution reconciliation | [trade_05_edit.py](your_optiver_workspace/market_maker/trade_05_edit.py) | Revises cancellation confirmation, inventory adoption, and order/position reconciliation in the `trade_05` framework. |

```text
trade_22 → trade_23 → trade_01 → trade_02 → earlier workspace trade_03
                                                ├── trade_04 → trade_05 → trade_05_edit
                                                └── preserved competition trade_03
```

These are separate versioned files, not a Python inheritance chain. The `trade_04/05` branches do not automatically include the final `trade_03` core-position or per-stock sizing changes.

### Models and supporting tools

- [gbdt.py](your_optiver_workspace/market_maker/gbdt.py) implements gradient-boosted trees in NumPy. It is a project module, not a same-name pip dependency.
- [trade_23_model.json](your_optiver_workspace/market_maker/trade_23_model.json) is the default shared model for `trade_23` and the `trade_01`–`trade_05_edit` family. [trade_23_model_2100.json](your_optiver_workspace/market_maker/trade_23_model_2100.json) is another saved snapshot, selectable with `--model`.
- `trade_22` expects `trade_22_model.json`; that model and the `trade_22_train.py` / `trade_22_sim.py` tools referenced in its comments are absent. Treat it as a historical reference until matching artifacts are restored.
- [test_inventory_hedging.py](your_optiver_workspace/market_maker/test_inventory_hedging.py) covers the hybrid inventory-hedging path.
- [correlation_study.py](your_optiver_workspace/research/correlation_study.py) and [analyze_pairs.py](your_optiver_workspace/research/analyze_pairs.py) study cross-stock relationships; [hedge_pairs.json](your_optiver_workspace/research/hedge_pairs.json) stores hedge-study parameters.
- [download_history.py](your_optiver_workspace/research/download_history.py) uses the historical-data API when the service and authentication are available. [recorder.py](your_optiver_workspace/research/recorder.py) captures live data through an exchange connection. [monitor.py](your_optiver_workspace/research/monitor.py) and [watch_bot.py](your_optiver_workspace/research/watch_bot.py) read local records or logs.

### Environment and usage

The original hosted environment used `/opt/venv/bin/python`, a preinstalled Optibook SDK, automatic credentials, and the workspace on `PYTHONPATH`. A local setup needs those conditions restored. Trading uses Python, NumPy, and the SDK; training, replay, and some research scripts also need Pandas. The custom GBDT does not require LightGBM, XGBoost, or scikit-learn. Dependency versions are not pinned here; use the original environment as the compatibility reference. See [api_reference.md](api_reference.md) and [AGENTS.md](AGENTS.md).

From the repository root, set the import path and enter the strategy directory:

```powershell
# PowerShell
$env:PYTHONPATH = "$((Resolve-Path .\your_optiver_workspace).Path);$env:PYTHONPATH"
Set-Location .\your_optiver_workspace\market_maker
```

```bash
# Linux
export PYTHONPATH="$PWD/your_optiver_workspace${PYTHONPATH:+:$PYTHONPATH}"
cd your_optiver_workspace/market_maker
```

Use the interpreter containing the required dependencies. The following are entry-point examples, not commands run as part of this documentation update:

```bash
# Offline: replay the final strategy with the saved model
python trade_23_sim.py --bot trade_03

# Offline: write a candidate model without replacing the competition model
python trade_23_train.py --out candidate_model.json

# Offline: compare execution variants
python trade_05_audit.py validation --output audit_local.jsonl

# Connected: compute signals without submitting orders
python trade_03.py --dry-run

# Connected: run the strategy for 30 minutes
python trade_03.py --duration 30

# Connected: attempt to close actual positions
python flatten.py
```

Keep training, tuning, and final test sessions separate in time. Replay reads `research/data/books_*.csv` and corresponding trade records; it does not establish live performance. `--dry-run` still connects to the exchange. Only one connection is allowed per team, so a separate bot, recorder, or close-out script can displace an existing connection. Disconnecting cancels orders but leaves positions. `flatten.py` uses bounded prices and a finite number of retries; inspect the reported remaining positions afterward.

### Repository map and version provenance

```text
optiver-workspace/
├── README.md / README.zh-CN.md
├── AGENTS.md / api_reference.md
└── your_optiver_workspace/
    ├── market_maker/          # strategies, models, training, replay, close-out
    │   └── archive/           # earlier workspace snapshot
    ├── common/               # shared market recorder
    ├── research/             # data capture, analysis, monitoring
    │   └── data/             # books, trades, orders, fills, signals, account logs
    └── optibook_guides/       # platform guide and notebook examples
```

On 2026-12-06, the team-designated final file was moved from `optiver/trade_03.py` into `market_maker/`. The prior workspace file was preserved as [archive/trade_03_workspace_previous.py](your_optiver_workspace/market_maker/archive/trade_03_workspace_previous.py). The final file raises CRWV's cap from 60 to 100 lots, adds SNDK/CRWV sizing overrides, and configures the NBIS core. The archive is for comparison, not a standalone launch entry point.

Final-file SHA-256: `E7CBF1D0C8CC1C3ADFC875F4334E909E6AEECD314A051918B8C13A1150B871AD`. Archived-file SHA-256: `D9DFE14C141FB2A54D67F6550A0E16AE33A6BB4A4EE02743EDB1496DB102FDB9`.

Runtime `*_state.json` files and logs can be regenerated; they do not replace trained models. Inherited comments may describe older defaults, so check the current `CONFIG`, implementation, and startup overrides.

The organizers ask teams to keep solutions private. Share the Devpost project page externally; retain code in private repositories. [Challenge code-sharing note](PLEASE_KEEP_CODE_PRIVATE.txt)
