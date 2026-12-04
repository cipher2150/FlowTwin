"""FlowTwin web app: routes, templates and the background cleanup task."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import plotly
from fastapi import FastAPI, Form, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import analysis, charts
from app.config import BASE_DIR, SAMPLES, settings
from app.services import kpis, loader, report, simulation, variants
from app.services.insights import fmt_days, fmt_inr, fmt_pct
from app.services.prediction import ModelError
from app.session import Session, cleanup_loop, get_session, new_session, set_cookie, sweep

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("flowtwin")
TABS = {"overview": "Overview", "map": "Process Map", "variants": "Variants & Bottlenecks",
        "conformance": "Conformance", "predictions": "Predictions", "simulator": "What-If Simulator",
        "report": "Report"}
PLOTLY_JS = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.temp_root.mkdir(parents=True, exist_ok=True)
    sweep()  # remove leftovers from a previous run
    task = asyncio.create_task(cleanup_loop())
    yield
    task.cancel()


app = FastAPI(title="FlowTwin", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "app" / "templates")
templates.env.filters.update(days=fmt_days, inr=fmt_inr, pct=fmt_pct)
templates.env.globals.update(ttl_minutes=settings.session_ttl_seconds // 60, max_upload_mb=settings.max_upload_mb,
                             tabs=TABS, samples=SAMPLES)


@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    """Reject oversized uploads before the body is read."""
    if request.method == "POST" and int(request.headers.get("content-length") or 0) > settings.max_upload_mb * 2**20:
        return HTMLResponse(f"This file is larger than {settings.max_upload_mb} MB. Please upload a smaller log.",
                            status_code=413)
    return await call_next(request)


def page(request: Request, template: str, /, **ctx) -> HTMLResponse:
    return templates.TemplateResponse(request, template, ctx)


def toast(response: Response, message: str, kind: str = "success") -> Response:
    response.headers["HX-Trigger"] = json.dumps({"toast": {"message": message, "kind": kind}})
    return response


def loaded_session(request: Request) -> Session | None:
    s = get_session(request)
    return s if s and s.df is not None else None


def expired(request: Request) -> HTMLResponse:
    return page(request, "partials/expired.html")


# ---------------------------------------------------------------- pages
@app.get("/", response_class=HTMLResponse)
def landing(request: Request):
    return page(request, "landing.html")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/vendor/plotly.min.js")
def plotly_js():
    """Serve the plotly.js bundled with the Python package, so figure JSON and renderer always match."""
    return FileResponse(PLOTLY_JS, media_type="application/javascript", headers={"Cache-Control": "max-age=86400"})


@app.post("/sample/{key}")
def load_sample(request: Request, key: str):
    if key not in SAMPLES:
        return RedirectResponse("/", status_code=303)
    s = new_session(request)
    s.df, s.quality = loader.load_log(settings.data_dir / SAMPLES[key]["file"])
    s.name, s.sample = SAMPLES[key]["title"], key
    return set_cookie(RedirectResponse("/dashboard", status_code=303), s)


@app.get("/upload", response_class=HTMLResponse)
def upload_page(request: Request):
    return page(request, "upload.html")


@app.post("/upload", response_class=HTMLResponse)
def upload(request: Request, file: UploadFile):
    name = Path(file.filename or "upload").name
    suffix = Path(name).suffix.lower()
    if suffix not in loader.ALLOWED_SUFFIXES:
        return page(request, "partials/alert.html", message="Please upload a .csv or .xes event log.")
    if (file.size or 0) > settings.max_upload_mb * 2**20:
        return page(request, "partials/alert.html", message=f"This file is larger than {settings.max_upload_mb} MB.")
    s = new_session(request)
    path = s.folder / f"upload{suffix}"
    with path.open("wb") as out:
        while chunk := file.file.read(2**20):
            out.write(chunk)
    try:
        s.raw = loader.read_event_file(path)
    except loader.LogError as exc:
        return set_cookie(page(request, "partials/alert.html", message=str(exc)), s)
    s.name = name
    mapping = loader.guess_mapping(s.raw)
    return set_cookie(page(request, "partials/mapping.html", **mapping_context(s, mapping)), s)


def mapping_context(s: Session, mapping: dict) -> dict:
    """Preview, column choices and a quality summary for the current mapping (or the error it causes)."""
    try:
        _, quality = loader.apply_mapping(s.raw, mapping)
        error = None
    except loader.LogError as exc:
        quality, error = None, str(exc)
    preview = s.raw.head(10)
    return {"columns": list(s.raw.columns), "mapping": mapping, "roles": loader.LABELS,
            "required": loader.REQUIRED, "quality": quality, "error": error, "file_name": s.name,
            "preview_cols": list(preview.columns), "preview_rows": preview.astype(str).values.tolist()}


def _form_mapping(case_id: str, activity: str, timestamp: str, resource: str) -> dict:
    return {"case_id": case_id or None, "activity": activity or None, "timestamp": timestamp or None,
            "resource": resource or None}


@app.post("/mapping/check", response_class=HTMLResponse)
def mapping_check(request: Request, case_id: str = Form(""), activity: str = Form(""),
                  timestamp: str = Form(""), resource: str = Form("")):
    s = get_session(request)
    if not s or s.raw is None:
        return expired(request)
    ctx = mapping_context(s, _form_mapping(case_id, activity, timestamp, resource))
    return page(request, "partials/quality.html", **ctx)


@app.post("/mapping", response_class=HTMLResponse)
def mapping_submit(request: Request, case_id: str = Form(""), activity: str = Form(""),
                   timestamp: str = Form(""), resource: str = Form("")):
    s = get_session(request)
    if not s or s.raw is None:
        return expired(request)
    mapping = _form_mapping(case_id, activity, timestamp, resource)
    try:
        s.df, s.quality = loader.apply_mapping(s.raw, mapping)
    except loader.LogError:
        return page(request, "partials/mapping.html", **mapping_context(s, mapping))
    s.raw, s.results = None, {}
    return Response(headers={"HX-Redirect": "/dashboard"})


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request):
    s = loaded_session(request)
    if not s:
        return RedirectResponse("/", status_code=303)
    return page(request, "dashboard.html", name=s.name, quality=s.quality)


# ---------------------------------------------------------------- tabs
@app.get("/tab/{tab}", response_class=HTMLResponse)
def tab(request: Request, tab: str):
    s = loaded_session(request)
    if not s:
        return expired(request)
    builder = TAB_BUILDERS.get(tab)
    if not builder:
        return page(request, "partials/alert.html", message="Unknown tab.")
    try:
        return page(request, f"tabs/{tab}.html", **builder(s))
    except Exception:  # log, don't crash: one failing analysis must not break the dashboard
        log.exception("Tab %s failed", tab)
        return page(request, "partials/alert.html",
                    message="We couldn't compute this view for your log. The other tabs still work.")


def overview_tab(s: Session) -> dict:
    cases = analysis.cases(s)
    weekly = kpis.weekly_volume(cases)
    peak = weekly.loc[weekly["cases"].idxmax()]
    corr = weekly["cases"].corr(weekly["avg_cycle"]) if len(weekly) > 3 else 0
    caption = (f"Volume peaks in the week of {peak['week']:%d %b %Y} with {int(peak['cases'])} new cases. "
               + ("Busier weeks are also slower, so extra volume turns straight into longer waits."
                  if corr > 0.3 else "Cycle time stays fairly stable when volume changes."))
    return {"k": kpis.overview(cases, s.df), "volume_chart": charts.cases_over_time(weekly), "volume_caption": caption,
            "insights": analysis.insight_list(s)[:5], "sla_note": analysis.sla_note(s)}


def map_tab(s: Session) -> dict:
    return map_context(s, "frequency", 100)


def map_context(s: Session, mode: str, pct: int) -> dict:
    mode = mode if mode in ("frequency", "performance") else "frequency"
    pct = min(max(pct, 10), 100)
    m = analysis.process_map(s, mode, pct)
    b = m["bottlenecks"][0] if m["bottlenecks"] else None
    caption = (f"Red arrows are the hand-offs where the most waiting time piles up. The worst is '{b['source']}' "
               f"→ '{b['target']}': {fmt_days(b['mean_days'])} on average, across {b['cases']:,} cases."
               if b else "This process has no hand-offs between steps yet.")
    return {"m": m, "mode": mode, "pct": pct, "map_caption": caption}


def variants_tab(s: Session) -> dict:
    vt = analysis.variant_table(s).head(15)
    waits = variants.waiting_table(analysis.edges(s)).head(10)
    rework = variants.rework_table(s.df, analysis.cases(s))
    resources = variants.resource_table(analysis.trans(s)).head(12)
    categorical, _ = kpis.attribute_columns(s.df)
    segments = {c: kpis.segment_stats(analysis.cases(s), c).head(8) for c in categorical[:3]}
    labels = [f"{r.source} → {r.target}" for r in waits.itertuples()]
    top = waits.iloc[0] if len(waits) else None
    return {
        "variants": vt, "waits": waits, "rework": rework, "resources": resources, "segments": segments,
        "avg_cycle": analysis.cases(s)["cycle_days"].mean(),
        "wait_chart": charts.horizontal_bars(labels, list(waits["total_days"]), "case-days", highlight=3),
        "wait_caption": (f"'{top.source}' → '{top.target}' alone accounts for {fmt_pct(top.time_share)} of all "
                         "waiting time. Speeding up this hand-off pays off the most." if top is not None else ""),
    }


def conformance_tab(s: Session) -> dict:
    fit = analysis.fitness(s)
    ref = analysis.reference(s)
    return {"fit": fit, "ref": ref, "gauge": charts.gauge(fit["fitness"]), "deviations": analysis.deviations(s),
            "rules": analysis.violations(s),
            "fit_caption": (f"{fmt_pct(fit['fit_share'])} of cases follow the reference process exactly. The rest skip, "
                        "repeat or reorder steps, as listed below.")}


def predictions_tab(s: Session) -> dict:
    _, _, source_note = analysis.split(s)
    try:
        model = analysis.model(s)
    except ModelError as exc:
        return {"error": str(exc)}
    scores = analysis.scores(s)
    counts = scores["level"].value_counts().to_dict() if scores is not None else {}
    return {"model": model, "scores": scores, "counts": counts, "source_note": source_note,
            "pretrained": model.get("source") != "this log"}


def simulator_tab(s: Session) -> dict:
    p = analysis.sim_params(s)
    acts = sorted(p.durations, key=lambda a: -len(p.durations[a]))
    rows = [{"activity": a, "people": p.people[a], "per_person": p.per_person[a],
             "avg_days": float(p.durations[a].mean())} for a in acts]
    return {"p": p, "rows": rows, "base": analysis.baseline(s)}


def report_tab(s: Session) -> dict:
    return {"insights": analysis.insight_list(s)}


TAB_BUILDERS = {"overview": overview_tab, "map": map_tab, "variants": variants_tab, "conformance": conformance_tab,
                "predictions": predictions_tab, "simulator": simulator_tab, "report": report_tab}


# ---------------------------------------------------------------- interactions
@app.get("/map", response_class=HTMLResponse)
def map_view(request: Request, mode: str = "frequency", pct: int = 100):
    s = loaded_session(request)
    if not s:
        return expired(request)
    return page(request, "partials/map_view.html", **map_context(s, mode, pct))


@app.get("/case", response_class=HTMLResponse)
def case_timeline(request: Request, case_id: str):
    s = loaded_session(request)
    if not s:
        return expired(request)
    events = s.df[s.df["case_id"] == case_id]
    gaps = events["timestamp"].diff().dt.total_seconds() / 86400
    rules = [r["description"] for r in analysis.violations(s) if case_id in r["all_case_ids"]]
    case = analysis.cases(s).set_index("case_id").loc[case_id] if len(events) else None
    return page(request, "partials/case_timeline.html", case_id=case_id, case=case, rules=rules,
                events=[{"activity": e.activity, "timestamp": e.timestamp, "resource": e.resource, "gap": g}
                        for e, g in zip(events.itertuples(), gaps, strict=True)])


@app.post("/predictions/train", response_class=HTMLResponse)
def retrain(request: Request):
    s = loaded_session(request)
    if not s:
        return expired(request)
    try:
        analysis.train(s)
    except ModelError as exc:
        return toast(page(request, "partials/alert.html", message=str(exc)), str(exc), "error")
    return toast(page(request, "tabs/predictions.html", **predictions_tab(s)), "Model retrained on this log.")


@app.post("/simulate", response_class=HTMLResponse)
async def simulate(request: Request):
    s = loaded_session(request)
    if not s:
        return expired(request)
    form = await request.form()
    p = analysis.sim_params(s)
    people = {}
    for act in p.durations:
        try:
            people[act] = min(max(int(form.get(f"people::{act}", p.people[act])), 1), 500)
        except ValueError:
            people[act] = p.people[act]
    try:
        change = min(max(float(form.get("arrival_change_pct", 0)), -90), 300)
    except ValueError:
        change = 0.0
    scenario = simulation.Scenario(people=people, arrival_change_pct=change,
                                   removed={a for a in p.durations if form.get(f"remove::{a}")},
                                   automated={a for a in p.durations if form.get(f"automate::{a}")})
    base = analysis.baseline(s)
    result = await asyncio.to_thread(simulation.simulate, p, scenario)
    rows = simulation.compare(base, result)
    cycle = rows[0]
    summary = (f"This scenario would {'cut' if cycle['change'] < 0 else 'raise'} the average cycle time by "
               f"{fmt_pct(abs(cycle['change']), 1)}, from {fmt_days(cycle['base'])} to {fmt_days(cycle['scenario'])}.")
    if overloaded := [a for a, u in result["utilisation"].items() if u > 0.95]:
        summary += f" Watch out: {', '.join(overloaded)} would be overloaded (over 95% busy)."
    return toast(page(request, "partials/sim_results.html", rows=rows, summary=summary,
                      util_chart=charts.utilisation(base["utilisation"], result["utilisation"])), "Simulation complete.")


# ---------------------------------------------------------------- report
def report_context(s: Session) -> dict:
    fit = analysis.fitness(s)
    return {
        "name": s.name, "generated": datetime.now().strftime("%d %b %Y, %H:%M"),
        "k": kpis.overview(analysis.cases(s), s.df), "insights": analysis.insight_list(s),
        "map_svg": analysis.process_map(s, "frequency", 80)["svg"], "variants": analysis.variant_table(s).head(5),
        "fit": fit, "rules": analysis.violations(s), "sla_note": analysis.sla_note(s),
    }


@app.get("/report.html")
def report_html(request: Request, download: int = 0):
    s = loaded_session(request)
    if not s:
        return RedirectResponse("/", status_code=303)
    html = report.render(templates.env, report_context(s))
    headers = {"Content-Disposition": 'attachment; filename="flowtwin-report.html"'} if download else {}
    return HTMLResponse(html, headers=headers)


@app.get("/report.pdf")
def report_pdf(request: Request):
    s = loaded_session(request)
    if not s:
        return RedirectResponse("/", status_code=303)
    try:
        pdf = report.to_pdf(report.render(templates.env, report_context(s)))
    except report.ReportError as exc:
        return HTMLResponse(f'<p style="font-family:sans-serif">{exc} <a href="/report.html?download=1">Download HTML</a></p>',
                            status_code=503)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="flowtwin-report.pdf"'})
