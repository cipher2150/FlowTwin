---
title: FlowTwin
emoji: 🔁
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: space.py
pinned: false
---

# FlowTwin: a self-service mini Digital Process Twin

**Upload a process event log and get the real process map, where time is lost, where the rules are broken, which open cases will miss their SLA, and what happens if you change something. Everything is explained in plain business language.**

FlowTwin is a FastAPI web app for procurement, order-to-cash and finance teams. It combines process mining (pm4py), SQL analytics (DuckDB in-memory), machine learning (XGBoost with SHAP explanations) and discrete-event simulation (SimPy). It uses no database and keeps nothing: each upload lives in memory for 30 minutes and is then deleted.

---

## The problem

Every ERP records *what happened* to each purchase order, sales order or invoice: which step, when and by whom. Teams still argue from gut feeling about why things are slow. Process-mining suites that answer this cost six figures and take months to roll out. FlowTwin answers the same five questions in a minute from a CSV export:

1. **What does the process really look like?** Process discovery
2. **Where is time lost?** Bottlenecks, rework loops, slow variants, slow people, vendors and regions
3. **Where are the rules broken?** Conformance checking against the ideal process and business rules
4. **Which open cases will breach their SLA?** Predictive ML, with a reason for every prediction
5. **What if we change something?** A what-if simulation (the "digital twin")

…plus a **downloadable executive report** (PDF or HTML) that states every finding in time, money and % of cases affected.

## Screenshots

| Process map (bottleneck hand-offs in red) | Executive report (PDF) |
|---|---|
| ![Process map](docs/process-map.png) | ![Report](docs/report.png) |

> To add dashboard screenshots, run the app, open each tab and save captures in `docs/`.

## Features

| Area | What you get |
|---|---|
| **Landing** | A one-line value proposition, three feature cards, *Upload your event log* and *Try with sample data* (4 bundled datasets) |
| **Upload & mapping** | Drag-and-drop CSV/XES (50 MB limit), automatic detection of case/activity/timestamp/resource columns with dropdowns to correct them, a 10-row preview, a live data-quality summary and friendly errors |
| **Overview** | KPI cards (cases, average/median cycle time, % SLA breach, rework rate, variants), a cases-over-time chart and the top 5 automatic insights |
| **Process map** | Graphviz SVG with zoom and pan, frequency or average-duration labels, a variant-coverage slider, and the top 3 bottleneck hand-offs in red |
| **Variants & bottlenecks** | Variant table (share, average duration, breach rate), waiting time per hand-off, rework loops, and resource, department, vendor and region performance |
| **Conformance** | Fitness gauge (Inductive Miner reference model and token-based replay), deviation types, business-rule violations, and a timeline for each case on click |
| **Predictions** | XGBoost breach classifier and remaining-time regressor (AUC, F1, MAE), open cases ranked by risk with colour badges, and SHAP reasons in plain English, e.g. *"High risk because: already open 33.2 days, vendor V-104, order value ₹1.8L."* |
| **What-if simulator** | A SimPy model learned from the log. Change the team size per step, remove or automate a step, or change the volume, and see baseline vs scenario (cycle time, throughput, waiting time, utilisation) |
| **Report** | One-click PDF (WeasyPrint) or HTML with KPIs, process map, ranked insights, recommendations, top variants and compliance |

Every chart has a one-line **"What this means"** caption generated from the numbers.

## Architecture

```mermaid
flowchart LR
    U["Browser<br/>HTMX · Tailwind · Plotly.js<br/>(renders only)"] -->|"upload, tab clicks, forms"| R["FastAPI routes<br/>app/main.py"]
    R -->|"HTML partials, figure JSON, SVG, PDF"| U
    R --> S[("Session store<br/>TTLCache 30 min<br/>+ per-session temp folder")]
    R --> A["analysis.py<br/>memoised per session"]
    A --> L["loader<br/>CSV/XES · mapping · cleaning"]
    A --> K["kpis<br/>DuckDB :memory: SQL"]
    A --> D["discovery<br/>DFG → Graphviz SVG"]
    A --> V["variants<br/>rework · bottlenecks · resources"]
    A --> C["conformance<br/>pm4py Inductive Miner + token replay · rules"]
    A --> P["prediction<br/>XGBoost + TreeSHAP"]
    A --> M["simulation<br/>SimPy twin"]
    A --> I["insights<br/>numbers → sentences"]
    R --> RP["report<br/>Jinja → HTML → WeasyPrint PDF"]
    T["background cleanup<br/>every 60 s"] --> S
```

```
FlowTwin/
├── app/
│   ├── main.py          # routes, tab builders, startup cleanup task
│   ├── analysis.py      # per-session memoised access to every result
│   ├── config.py        # settings (env vars) + bundled sample catalogue
│   ├── session.py       # cookie session ID, TTL cache, temp folders, sweep
│   ├── charts.py        # Plotly figures in one theme (server-side)
│   ├── services/        # loader, kpis, discovery, variants, conformance,
│   │                    # prediction, simulation, insights, report
│   ├── templates/       # Jinja2: pages, dashboard tabs, partials, report
│   └── static/          # logo, ~110 lines of JS (rendering only) and CSS
├── data/                # synthetic sample logs + reference models (see data/README.md)
├── models/              # pre-trained demo models (.joblib)
├── scripts/             # generate_sample_data.py, train_demo_models.py
├── tests/               # pytest: loader, KPIs, discovery, conformance, prediction, simulation, app
├── docs/                # README images
├── Dockerfile
├── space.py             # Hugging Face Space entry point (Gradio SDK runtime)
├── packages.txt         # system packages the Space installs
└── requirements.txt
```

## How the no-database design works

* **Session:** visiting the app and loading a log creates a random session ID (`secrets.token_urlsafe`) in an `HttpOnly` cookie. That ID is the only thing the browser stores.
* **Memory only:** the parsed log, and every result computed from it, live in a `cachetools.TTLCache` with a 30-minute TTL. Results are memoised per session, so switching tabs is instant.
* **Temp files:** an uploaded file is written to its own `tempfile` folder (`/tmp/flowtwin/<session-id>/`) for parsing. A background task runs every 60 s, expires old sessions and deletes every folder that no live session owns. Leftovers are also removed at startup. Uploading a new file deletes the previous session at once.
* **SQL without persistence:** KPIs, segment statistics and the directly-follows graph are SQL queries on a throwaway `duckdb.connect(":memory:")` with the DataFrame registered as a table.
* **All computation on the server:** the browser receives HTML, SVG and Plotly figure JSON and only renders them. Nothing is computed in JavaScript, and nothing goes into localStorage.
* **Trade-off:** because sessions are in process memory, run **one** Uvicorn worker. A restart drops all sessions, which is the intended zero-retention behaviour.

## Event log format

One row per event. Required: **case ID**, **activity**, **timestamp**. Optional: **resource**. Any other column that is constant within a case (department, vendor, region, order value…) is picked up automatically as a case attribute. It is then used in the segment analysis, the insights and as a model feature. A numeric `sla_days` column sets the SLA per case. Without one, the SLA is the 80th-percentile cycle time, and the app says so.

For conformance, the bundled samples come with a reference model in `data/reference_models/`. For an uploaded log, the most common path is used as the reference and the app says so.

## Run locally

Requires Python 3.11+ and Graphviz. Pango is only needed for PDF export.

```bash
# macOS:  brew install graphviz pango
# Debian: sudo apt install graphviz libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz-subset0
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload            # http://localhost:8000
```

On Apple Silicon, WeasyPrint may need `export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib` to find Pango. If PDF export isn't available, the app still offers the HTML report.

```bash
pytest -q          # 32 tests on the sample data
ruff check .
python scripts/generate_sample_data.py   # regenerate data/ (seed 42)
python scripts/train_demo_models.py      # retrain models/ from data/
```

### Docker

```bash
docker build -t flowtwin .
docker run -p 7860:7860 flowtwin                    # http://localhost:7860
docker run -e PORT=8000 -p 8000:8000 flowtwin       # PORT is respected
```

### Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `7860` | Port Uvicorn listens on (Docker) |
| `SESSION_TTL_SECONDS` | `1800` | How long an upload is kept |
| `CLEANUP_INTERVAL_SECONDS` | `60` | How often expired sessions and folders are deleted |
| `MAX_UPLOAD_MB` | `50` | Upload size limit |
| `MAX_SESSIONS` | `200` | Concurrent sessions kept in memory (oldest evicted first) |
| `COOKIE_SECURE` | `false` | Set `true` behind HTTPS when embedded in an iframe (sends `SameSite=None; Secure`) |

## Deploy

### Hugging Face Spaces (free, Gradio SDK)

The Space uses the free **Gradio** SDK only as a Python runtime. It runs `space.py`, which starts FlowTwin's FastAPI app on port 7860, and installs the system packages in `packages.txt`. The settings are in the header at the top of this README.

1. Create a new Space: choose the **Gradio** SDK, the **Blank** template and **CPU basic (free)** hardware.
2. Install Git LFS (`brew install git-lfs && git lfs install`) and move the binary files to it: `git lfs migrate import --include="*.joblib,*.png" --everything`. Hugging Face rejects plain binary files.
3. Push this repository to the Space: `git push --force https://huggingface.co/spaces/<you>/flowtwin main`. Log in with a **Write** access token as the password.
4. In *Settings → Variables*, set `COOKIE_SECURE=true`. The Space page embeds the app in an iframe, so the session cookie must be `SameSite=None; Secure`. Browsers that block third-party cookies still work on the direct `https://<you>-flowtwin.hf.space` URL.

### Render

1. **New → Web Service**, connect the repository, and choose the **Docker** runtime.
2. Leave the start command empty: the Dockerfile's `CMD` reads Render's `PORT`.
3. Set the health check path to `/healthz`.

Free instances sleep when idle, so the first request after a pause takes about 30 s. In local measurements the app uses about 350 MB of RAM with the P2P sample loaded, which fits the 512 MB free tier with little headroom. Use a larger instance for big logs.

## Sample data

Four ready-made datasets are generated reproducibly by `scripts/generate_sample_data.py`. All are **synthetic**, and all contain deliberate, discoverable patterns. See [`data/README.md`](data/README.md) for the data dictionary.

| Dataset | Cases | Highlights |
|---|---:|---|
| Purchase-to-Pay (CSV + XES) | 2,000 (+200 open) | Approval bottleneck, price/quantity rework, maverick buying, slow vendors and region, month-end peaks |
| Order-to-Cash | 1,500 | Slow credit analyst, late carrier, slow wholesale payments |
| Invoice processing | 1,000 | Slow department approvals, clarification loops |

## Business impact example (sample P2P data)

Running FlowTwin on `purchase_to_pay.csv` (2,000 purchase orders, 2024) produces these findings, word for word:

* **SLA:** 24% of cases (477) missed their 30-day SLA. Late cases finished **9.7 days** after the deadline on average.
* **Biggest bottleneck:** the hand-off from *Send PO to Vendor* to *Record Goods Receipt* (vendor delivery) takes 8.8 days on average and is **31% of all process time**.
* **Workload hotspot:** *Suresh Patel* takes **9.3 days** on average for *Approve Payment*, compared with 2.5 days for colleagues. That adds **4,732 case-days** of waiting across 690 cases. *Recommendation: rebalance approvals or add a delegate.*
* **Compliance:** 126 cases (6.3%) break at least one business rule. The most common is *goods must be received before the invoice is paid*: 57 cases covering **₹1.2Cr of spend** paid without proof of delivery.
* **Rework:** *Approve PO* is repeated in 15% of orders because of price or quantity changes. Those orders take **5.6 days longer**, about 1,700 case-days in total.
* **Segments:** vendors **V-104 and V-117** take 8.8 days longer than average and breach SLA 48% of the time. Region **East** takes 5 days longer. Orders above **₹5.5L** take 4.9 days longer and breach SLA 40% of the time, compared with 22% for the rest.
* **Seasonality:** orders raised in the last 5 days of a month (29% of volume) take **24% longer**.
* **Conformance:** fitness is **97%** against the reference process, and 70% of orders follow it exactly.
* **Prediction:** the pre-trained model ranks the 200 open orders by risk (AUC ≈ 0.75). The riskiest come with reasons such as *already open 33 days, vendor V-104*.
* **What-if:** in the simulator, automating *Approve Payment* cuts the average cycle time by about **19%**. Growing volume by 20% with the same teams raises the cycle time by about 13%, because queues build up.

## Modelling notes

* **Prediction:** the training rows are *prefixes* of completed cases (each case as it looked after each event), so the model sees the same partial information it gets for open cases. The train/test split is by case, so no case leaks between the two. The SHAP values are XGBoost's native TreeSHAP (`pred_contribs=True`), the same values the `shap` package's TreeExplainer computes, without that dependency.
* **Simulation:** cases arrive as a Poisson process at the observed rate. Routing follows the observed directly-follows probabilities, and step durations are resampled from the observed hand-off times. Team capacity comes from Little's law, so the simulated baseline matches the observed cycle time (within ±15%, checked in the tests). Baseline and scenario use common random numbers, so differences come from the change, not from chance.

## License note

FlowTwin uses [pm4py](https://pm4py.fit.fraunhofer.de/), which is licensed under **AGPL-3.0**. Publishing this app's source code (for example in a public repository) keeps a hosted deployment compliant. Choose an AGPL-compatible license for the repository.
