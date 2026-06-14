"""HTML / CSS shell for the static Presentation page.

Holds the single page-skeleton string + the design-system CSS. Both tabs slot
into the same shell so spacing, typography, and print rules stay consistent.
"""
from __future__ import annotations

from datetime import datetime

from ..theme import PINK, TEAL, NAVY, CREAM, AMBER, RED, GREEN, BLUE, FONT_SANS, FONT_MONO


_CSS = f"""
:root {{
  --pink: {PINK};
  --teal: {TEAL};
  --navy: {NAVY};
  --cream: {CREAM};
  --amber: {AMBER};
  --red: {RED};
  --green: {GREEN};
  --blue: {BLUE};
}}

* {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0;
  font-family: {FONT_SANS};
  background: var(--cream); color: var(--navy);
  font-size: 14px; line-height: 1.55;
}}
code, .num {{
  font-family: {FONT_MONO};
  font-size: 0.92em;
}}
code {{
  background: #f0e8dc;
  padding: 1px 5px; border-radius: 3px;
}}

/* Header */
header {{
  background: var(--navy); color: white;
  padding: 18px 30px;
}}
header h1 {{
  margin: 0; font-size: 22px; font-weight: 600;
}}
header .subtitle {{
  opacity: 0.7; font-size: 13px; margin-top: 4px;
}}

/* Scope ribbon - hero strip showing the breadth at first glance */
.scope-ribbon {{
  background: linear-gradient(180deg, #fdf6ee 0%, #ffffff 100%);
  border-bottom: 1px solid #e0d8cc;
  padding: 22px 30px 18px;
}}
.scope-headline {{
  max-width: 1080px; margin: 0 auto 14px;
  font-size: 14.5px; color: #2a2f44; line-height: 1.55;
}}
.scope-headline strong {{
  color: var(--pink);
}}
.scope-strip {{
  max-width: 1080px; margin: 0 auto;
  display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px;
}}
.scope-cell {{
  background: white; border: 1px solid #e3e6ec;
  border-radius: 6px; padding: 10px 12px;
  border-top: 2px solid var(--pink);
}}
.scope-cell .scope-num {{
  font-family: {FONT_MONO};
  font-size: 22px; font-weight: 600; color: var(--navy);
}}
.scope-cell .scope-lbl {{
  font-size: 10.5px; color: #5a5f76; margin-top: 4px;
  line-height: 1.35;
}}

/* Nav tabs */
.tabs {{
  display: flex; gap: 4px;
  background: white; padding: 0 30px;
  border-bottom: 1px solid #e0d8cc;
  position: sticky; top: 0; z-index: 10;
}}
.tab-btn {{
  padding: 14px 22px; cursor: pointer;
  background: transparent; border: none;
  border-bottom: 3px solid transparent;
  font: inherit; color: #666; font-weight: 500;
}}
.tab-btn.active {{
  border-bottom-color: var(--pink); color: var(--navy);
}}
.tab-btn:hover {{ color: var(--navy); }}

.tab-content {{ display: none; padding: 24px 30px 40px; }}
.tab-content.active {{ display: block; }}
.tab-intro {{
  max-width: 1080px; margin: 0 auto 16px;
  color: #4a4f66; font-size: 13px; line-height: 1.65;
}}

/* Report shell - 1080px column of stacked sections */
.report-shell {{
  max-width: 1080px; margin: 0 auto;
  display: grid; gap: 14px;
}}
.report-section {{
  background: white;
  border: 1px solid #e3e6ec; border-radius: 6px;
  break-inside: avoid;
}}
.report-section .section-head {{
  display: flex; align-items: center; gap: 12px;
  padding: 10px 18px;
  background: #f7f8fa;
  border-bottom: 1px solid #e3e6ec;
  border-radius: 6px 6px 0 0;
}}
.report-section .section-num {{
  font-family: {FONT_MONO};
  font-size: 10px; letter-spacing: 0.08em;
  color: #8b90a8;
}}
.report-section .section-title {{
  font-size: 11px; font-weight: 600;
  letter-spacing: 0.05em; text-transform: uppercase;
  color: var(--navy);
}}
.report-section .section-body {{ padding: 16px 18px; }}
.report-section .section-body p {{ margin: 6px 0 10px; }}
.report-section .section-body p.lead {{
  font-size: 12.5px; color: #4a4f66;
}}

h4.subhead {{
  font-size: 12px; font-weight: 600;
  margin: 16px 0 8px;
  color: var(--pink);
  text-transform: uppercase; letter-spacing: 0.04em;
}}

/* Tables */
.term-table, .metric-table {{
  width: 100%; border-collapse: collapse; font-size: 12.5px;
}}
.term-table th, .term-table td,
.metric-table th, .metric-table td {{
  padding: 9px 11px; text-align: left;
  border-bottom: 1px solid #e3e6ec; vertical-align: top;
}}
.term-table th, .metric-table th {{
  font-family: {FONT_MONO};
  font-size: 10px; letter-spacing: 0.05em;
  text-transform: uppercase;
  color: #8b90a8; background: #f7f8fa; font-weight: 500;
}}
.metric-table td.num {{ font-family: {FONT_MONO}; }}

/* KPI grid */
.kpi-grid-4 {{
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;
}}
.kpi-card {{
  background: #f7f8fa;
  border: 1px solid #e3e6ec; border-radius: 5px;
  padding: 12px 14px;
}}
.kpi-card.kpi-success {{ border-top: 2px solid var(--green); }}
.kpi-card.kpi-factual {{ border-top: 2px solid var(--blue); }}
.kpi-card.kpi-sat     {{ border-top: 2px solid var(--pink); }}
.kpi-card.kpi-attr    {{ border-top: 2px solid var(--amber); }}
.kpi-card .kpi-label {{
  font-family: {FONT_MONO};
  font-size: 9px; letter-spacing: 0.1em;
  text-transform: uppercase; color: #8b90a8;
  margin-bottom: 6px;
}}
.kpi-card .kpi-val {{
  font-family: {FONT_MONO};
  font-size: 19px; font-weight: 500; color: var(--navy);
}}
.kpi-card .kpi-ci {{
  font-family: {FONT_MONO};
  font-size: 10px; color: #8b90a8; margin-top: 4px;
}}

/* SCQR grid */
.scqr-grid {{
  display: grid; grid-template-columns: 70px 1fr;
  border: 1px solid #e3e6ec; border-radius: 4px;
  overflow: hidden;
  font-size: 12.5px;
}}
.scqr-grid > div {{
  padding: 10px 13px;
  border-bottom: 1px solid #e3e6ec;
}}
.scqr-grid > div:nth-last-child(-n+2) {{ border-bottom: none; }}
.scqr-grid > div:nth-child(odd) {{
  background: #f7f8fa;
  font-family: {FONT_MONO};
  font-size: 10px; letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #8b90a8; font-weight: 600;
}}

/* Callout boxes */
.rule-box {{
  border: 1px solid #e3e6ec;
  border-left: 3px solid var(--blue);
  padding: 12px 14px;
  background: #f0f4ff;
  border-radius: 0 4px 4px 0;
  font-family: {FONT_MONO};
  font-size: 11px; line-height: 1.75;
  color: #2c3247;
}}
.rule-box strong {{ color: var(--navy); }}

.strength-card {{
  background: #f0fdf4;
  border: 1px solid #bbf7d0; border-left: 3px solid var(--green);
  border-radius: 5px; padding: 12px 14px; margin-bottom: 10px;
}}
.focus-item {{
  background: #fefce8;
  border: 1px solid #fde68a; border-left: 3px solid var(--amber);
  padding: 12px 14px; border-radius: 5px; margin-bottom: 10px;
}}
.action-item {{
  background: #f7f8fa;
  border: 1px solid #e3e6ec; border-left: 3px solid var(--blue);
  padding: 12px 14px; border-radius: 5px; margin-bottom: 10px;
}}
.card-title {{
  font-size: 13px; font-weight: 600; margin-bottom: 6px; color: var(--navy);
}}
.card-body {{
  font-size: 12px; color: #4a4f66; line-height: 1.65;
}}

/* Status pills (owner / due / verify) */
.pill {{
  display: inline-block; padding: 2px 9px;
  font-family: {FONT_MONO};
  font-size: 9px; letter-spacing: 0.04em;
  border-radius: 3px; margin: 4px 4px 0 0;
  background: #f7f8fa; color: #4a4f66;
}}
.pill-owner  {{ background: #dbeafe; color: #1e40af; }}
.pill-due    {{ background: #fef3c7; color: #92400e; }}
.pill-verify {{ background: #dcfce7; color: #166534; }}

.caveat-list {{
  padding-left: 20px;
  font-size: 12.5px; line-height: 1.75; color: #4a4f66;
}}
.caveat-list li {{ margin-bottom: 6px; }}

/* Embedded chart images */
.embed-chart {{
  max-width: 100%;
  border: 1px solid #e3e6ec; border-radius: 4px;
  margin-top: 10px; display: block;
}}

footer {{
  padding: 22px 30px;
  color: #999; font-size: 12px;
  text-align: center;
  border-top: 1px solid #e0d8cc;
  background: white;
}}

/* Print - clean page breaks between sections, hide nav */
@media print {{
  body {{ background: white; }}
  .tabs {{ display: none; }}
  .tab-content {{ display: block !important; padding: 16px 0 !important; }}
  .tab-content + .tab-content {{ page-break-before: always; }}
  .report-section {{ page-break-inside: avoid; }}
  .embed-chart {{ max-height: 6in; }}
  header {{ background: white; color: var(--navy); border-bottom: 2px solid var(--navy); }}
}}
"""

_JS = """
function showTab(name, btn) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById(name).classList.add('active');
  window.scrollTo({ top: 0, behavior: 'smooth' });
}
"""


def render_shell(tab1_html: str, tab2_html: str,
                  run_date: str | None = None,
                  champion: str = "LR",
                  pr_auc: float = 0.5074,
                  sanity: str = "FAIL") -> str:
    """Compose the full standalone HTML document.

    Args
    ----
    tab1_html : Findings section HTML (10 subsections, M1->M5).
    tab2_html : Approach section HTML (6 subsections, A–F).
    run_date  : ISO date string. Defaults to today (for the header subtitle).
    champion, pr_auc, sanity : header chips showing the headline finding upfront.
    """
    run_date = run_date or datetime.now().strftime("%Y-%m-%d")
    sanity_color = "var(--red)" if sanity.upper() == "FAIL" else "var(--green)"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fintech Bank Fraud Detection - Presentation</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>{_CSS}</style>
</head>
<body>

<header>
  <h1>Fintech Bank Fraud Detection - Presentation</h1>
  <div class='subtitle'>
    Run date: {run_date}
    &nbsp;·&nbsp; Champion: <code>{champion}</code>
    &nbsp;·&nbsp; PR-AUC: <code>{pr_auc:.4f}</code>
    &nbsp;·&nbsp; Sanity: <span style='color:{sanity_color};font-weight:600'>{sanity}</span>
  </div>
</header>

<div class='scope-ribbon'>
  <div class='scope-headline'>
    The goal: a fraud model + descriptive analysis on 200 customers × 100 merchants × 100k transactions.
    The delivery is a <strong>production-grade detection pipeline</strong> - runnable in one command.
  </div>
  <div class='scope-strip'>
    <div class='scope-cell'><div class='scope-num'>5</div><div class='scope-lbl'>milestones (M1 EDA -> M5 deploy)</div></div>
    <div class='scope-cell'><div class='scope-num'>6</div><div class='scope-lbl'>DuckDB layered tables (stg · clean · mart · ml · pred · monitor)</div></div>
    <div class='scope-cell'><div class='scope-num'>4</div><div class='scope-lbl'>model families benchmarked (LR · DT · RF · LGBM)</div></div>
    <div class='scope-cell'><div class='scope-num'>4</div><div class='scope-lbl'>tier triage layer (clear · low · medium · high)</div></div>
    <div class='scope-cell'><div class='scope-num'>3</div><div class='scope-lbl'>deliverable surfaces (notebook · presentation · live dashboard)</div></div>
    <div class='scope-cell'><div class='scope-num'>1</div><div class='scope-lbl'>command to reproduce (<code>python run_pipeline.py</code>)</div></div>
  </div>
</div>

<nav class='tabs'>
  <button class='tab-btn active' onclick="showTab('tab1', this)">Tab 1 - Findings (M1 -> M5)</button>
  <button class='tab-btn' onclick="showTab('tab2', this)">Tab 2 - End-to-End Approach</button>
</nav>

<section id='tab1' class='tab-content active'>
  <p class='tab-intro'><strong>Progressive walk through the 5-milestone build</strong>, mirroring the source notebook order: <em>M1 EDA &rarr; M2 split &amp; leakage &rarr; M3 model ladder &amp; sanity &rarr; M4 evaluation &amp; 4-tier triage &rarr; M5 production deliverable</em>. Each milestone has its own rule-box verdict; verdict + strong opinions land at the end (sections 07–09) after the evidence is laid out - not frontloaded. Every chart is base64-embedded; the file is standalone and viewable when emailed or shared by link.</p>
  {tab1_html}
</section>

<section id='tab2' class='tab-content'>
  <p class='tab-intro'><strong>How the work was structured to mirror a real production cycle.</strong> 5-milestone workflow plan, DWH-first DuckDB architecture, analyst-engineer mindset case examples, production swap path (DuckDB -> BigQuery · cron -> Airflow · FastAPI -> Cloud Run), and proactive data-ownership stance. The model is the easy part; this tab shows why the surrounding pipeline + monitor + deploy path matters.</p>
  {tab2_html}
</section>

<footer>
  Generated by <code>pipeline.dashboard.presentation.build</code> · {run_date}
  &nbsp;·&nbsp; DuckDB + scikit-learn + Plotly &nbsp;·&nbsp; offline-ready single file
</footer>

<script>{_JS}</script>
</body>
</html>
"""
