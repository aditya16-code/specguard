"""SpecGuard live demo — high-contrast, Stripe Docs / Linear inspired UI."""
from datetime import date
import hmac
import html
import json
import os
from pathlib import Path
import re
import shutil
import time

import gradio as gr

from app.generation import answer_question
from app.retrieval import available_doc_ids, reload_index

ALL_DOCUMENTS = "All documents"
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".md"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

CSS = """
:root, .gradio-container, .dark {
    --body-background-fill: #090d16 !important;
    --background-fill-primary: #111827 !important;
    --background-fill-secondary: #0b1220 !important;
    --border-color-primary: #1f2937 !important;
    --block-background-fill: #111827 !important;
    --block-border-color: #1f2937 !important;
    --block-title-background-fill: transparent !important;
    --block-title-border-width: 0 !important;
    --block-title-text-color: #94a3b8 !important;
    --block-label-background-fill: transparent !important;
    --block-label-border-width: 0 !important;
    --block-label-text-color: #94a3b8 !important;
    --input-background-fill: #0b1220 !important;
    --input-border-color: #334155 !important;
    --input-placeholder-color: #64748b !important;
    --body-text-color: #f1f5f9 !important;
    --button-secondary-background-fill: #111827 !important;
    --button-secondary-border-color: #334155 !important;
    --button-secondary-text-color: #e2e8f0 !important;
}

body, .gradio-container {
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif !important;
    background: #090d16 !important;
    color: #f1f5f9 !important;
}
.gradio-container {
    max-width: 820px !important;
    margin: 0 auto !important;
    padding: 36px 24px 48px !important;
}
.gradio-container .block,
.gradio-container .form {
    border-radius: 12px !important;
    box-shadow: none !important;
}

/* Strip Gradio's heavy purple label pills */
.gradio-container label span,
.gradio-container span[data-testid="block-info"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 0 6px 0 !important;
    color: #94a3b8 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    text-transform: uppercase !important;
    white-space: nowrap !important;
}

/* Inputs & buttons */
.gradio-container input,
.gradio-container textarea {
    color: #f8fafc !important;
    border-radius: 8px !important;
    font-size: 14px !important;
}
.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
    color: #64748b !important;
}
.gradio-container button.primary {
    background: #4f46e5 !important;
    border: 1px solid #6366f1 !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    height: 44px !important;
    transition: background 0.15s ease !important;
}
.gradio-container button.primary:hover {
    background: #6366f1 !important;
}
.gradio-container button.secondary {
    background: #111827 !important;
    border: 1px solid #263244 !important;
    color: #cbd5e1 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease !important;
}
.gradio-container button.secondary:hover {
    background: #172033 !important;
    border-color: #4f46e5 !important;
    color: #f8fafc !important;
}

/* Alignment */
.controls-row {
    display: flex !important;
    align-items: flex-end !important;
    gap: 12px !important;
}
.controls-row > * { min-width: 0 !important; }
.gradio-container a { color: #93c5fd !important; text-decoration: none !important; }
.gradio-container a:hover { text-decoration: underline !important; }

/* Custom header */
.sg-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    margin-bottom: 20px;
}
.sg-title {
    margin: 0;
    font-size: 30px;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #f8fafc;
}
.sg-subtitle {
    margin: 6px 0 0;
    font-size: 14px;
    color: #94a3b8;
}
.sg-header-right {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-shrink: 0;
}
.sg-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, monospace;
    background: #111827;
    border: 1px solid #1f2937;
    color: #cbd5e1;
}
.sg-dot {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: #22c55e;
}

/* Output card */
.sg-card {
    background: #111827;
    border: 1px solid #1f2937;
    border-radius: 12px;
    padding: 20px 22px;
    margin-top: 6px;
}
.sg-empty {
    background: #0d1322;
    border: 1px dashed #263244;
    border-radius: 12px;
    padding: 22px;
    text-align: center;
    color: #94a3b8;
    font-size: 14px;
    margin-top: 6px;
}
.sg-pills {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-bottom: 12px;
}
.pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.03em;
    font-family: ui-monospace, SFMono-Regular, monospace;
}
.pill-green { background: #052e16; border: 1px solid #166534; color: #86efac; }
.pill-amber { background: #451a03; border: 1px solid #b45309; color: #fde68a; }
.pill-red { background: #450a0a; border: 1px solid #991b1b; color: #fca5a5; }
.pill-slate { background: #1e293b; border: 1px solid #334155; color: #e2e8f0; }

.sg-answer {
    margin: 0 0 12px;
    font-size: 17px;
    line-height: 1.55;
    font-weight: 600;
    color: #f8fafc;
}
.evidence {
    border-left: 3px solid #6366f1;
    background: #0b1220;
    border-top: 1px solid #1e293b;
    border-right: 1px solid #1e293b;
    border-bottom: 1px solid #1e293b;
    color: #e2e8f0;
    padding: 12px 14px;
    border-radius: 0 8px 8px 0;
    font-family: ui-monospace, SFMono-Regular, monospace;
    font-size: 12.5px;
    line-height: 1.55;
    margin-top: 10px;
}
.evidence-meta {
    display: block;
    margin-top: 6px;
    color: #94a3b8;
    font-size: 11.5px;
}

/* Metrics footer */
.sg-metrics {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px;
    margin-top: 24px;
}
.sg-metric {
    padding: 5px 12px;
    border-radius: 999px;
    background: #0f172a;
    border: 1px solid #1e293b;
    color: #94a3b8;
    font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, monospace;
}
.sg-metric strong { color: #e2e8f0; font-weight: 600; }

.sg-guide { border: 1px solid #232838; border-radius: 12px; padding: 14px 16px; margin: 4px 0 10px; background: #10141f; }
.sg-guide-title { font-size: 13px; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; color: #c7cede; margin-bottom: 10px; }
.sg-guide-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
@media (max-width: 640px) { .sg-guide-grid { grid-template-columns: 1fr; } }
.sg-guide-head { font-size: 12px; font-weight: 700; margin-bottom: 6px; }
.sg-guide-bad { color: #f0b35e; }
.sg-guide-good { color: #4ade80; }
.sg-guide-item { font-size: 13px; color: #aab4c8; margin: 3px 0; }
.sg-guide-tip { font-size: 12.5px; color: #8b96ad; margin-top: 10px; line-height: 1.5; }

.sg-section-label {
    margin: 14px 0 4px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #94a3b8;
}
"""

PRESETS = [
    ("Return window (v2.0)", "What is the return window?", ""),
    ("Return window (as of 2025-06-01)", "What is the return window?", "2025-06-01"),
    ("Hinglish allowance query", "Khana khane ke liye roz kitna allowance milta hai?", ""),
    ("CEO salary (abstain test)", "What is the salary of the CEO?", ""),
]


def _render_header() -> str:
    count = len(available_doc_ids())
    return (
        '<div class="sg-header">'
        '  <div>'
        '    <h1 class="sg-title">SpecGuard</h1>'
        '    <p class="sg-subtitle">Version-aware, citation-grounded policy QA with deterministic verification</p>'
        '  </div>'
        '  <div class="sg-header-right">'
        f'    <span class="sg-badge"><span class="sg-dot"></span>{count} active docs</span>'
        '    <a class="sg-badge" href="https://github.com/aditya16-code/specguard" target="_blank" rel="noopener">GitHub ↗</a>'
        '  </div>'
        '</div>'
    )


def _is_valid_date(value: str) -> bool:
    if not DATE_RE.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
        return True
    except ValueError:
        return False


def _render_notice(badge: str, pill_cls: str, message: str) -> str:
    return (
        '<div class="sg-card">'
        f'  <div class="sg-pills"><span class="pill {pill_cls}">{html.escape(badge)}</span></div>'
        f'  <p class="sg-answer" style="margin-bottom:0">{html.escape(message)}</p>'
        '</div>'
    )


def ask(question, as_of, scope=ALL_DOCUMENTS):
    """Always return fresh HTML so a failed request never leaves a stale answer."""
    q = (question or "").strip()
    if not q:
        return (
            '<div class="sg-empty">'
            'Enter a policy question above, or click one of the demo scenarios to try SpecGuard.'
            '</div>'
        ), gr.update()

    as_of_clean = (as_of or "").strip() or None
    if as_of_clean and not _is_valid_date(as_of_clean):
        return _render_notice(
            "INVALID DATE",
            "pill-amber",
            "Please enter the 'As of date' in YYYY-MM-DD format (e.g. 2025-06-01).",
        ), gr.update()

    doc_id = None if scope in (None, "", ALL_DOCUMENTS) else scope
    started = time.time()
    try:
        result = answer_question(q, as_of=as_of_clean, doc_id=doc_id)
    except Exception as error:
        import traceback; traceback.print_exc(); print("Demo ask failed:", repr(error), flush=True)
        return _render_notice(
            "ERROR",
            "pill-red",
            "Something went wrong while processing this question. Please try again.",
        ), gr.update()
    elapsed_ms = round((time.time() - started) * 1000)

    verified = bool(result.get("verified"))
    pills = (
        '<span class="pill pill-green">VERIFIED</span>'
        if verified
        else '<span class="pill pill-amber">ABSTAINED</span>'
    )
    if result.get("version"):
        pills += (
            f'<span class="pill pill-slate">'
            f'{html.escape(str(result.get("doc_id", "")))} · '
            f'{html.escape(str(result["version"]))}</span>'
        )
    if as_of_clean:
        pills += f'<span class="pill pill-slate">as of {html.escape(as_of_clean)}</span>'
    if result.get("rerank_score") is not None:
        pills += f'<span class="pill pill-slate">rerank {html.escape(str(result["rerank_score"]))}</span>'
    pills += f'<span class="pill pill-slate">{elapsed_ms} ms</span>'
    if result.get("cached"):
        pills += '<span class="pill pill-slate">cached</span>'

    evidence_html = ""
    for c in result.get("citations") or []:
        evidence_html += (
            f'<div class="evidence">“{html.escape(str(c.get("quote", "")))}”'
            f'<span class="evidence-meta">— {html.escape(str(c.get("section", "")))} · '
            f'{html.escape(str(c.get("version", "")))}</span></div>'
        )

    card = (
        '<div class="sg-card">'
        f'  <div class="sg-pills">{pills}</div>'
        f'  <p class="sg-answer">{html.escape(str(result.get("answer", "")))}</p>'
        f'  {evidence_html}'
        '</div>'
    )
    suggestion = result.get("suggested_query")
    if suggestion:
        return card, gr.update(value="", placeholder=f'Try: "{suggestion}"')
    return card, gr.update()


def _supersede_other_md_versions(sample: Path, doc_id: str, keep_name: str) -> None:
    """Mark other active .md files with the same doc_id as superseded.

    Without this, ingesting a new Markdown version leaves two active
    versions and select_current_documents() raises on reload.
    """
    for path in sample.glob("*.md"):
        if path.name == keep_name:
            continue
        text = path.read_text(encoding="utf-8")
        if not text.lstrip().startswith("---"):
            continue
        parts = text.split("---", 2)
        if len(parts) < 3:
            continue
        meta = {}
        for line in parts[1].splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
        if meta.get("doc_id") == doc_id and meta.get("status") == "active":
            new_front = re.sub(
                r"(?m)^status:.*$", "status: superseded", parts[1]
            )
            path.write_text("---" + new_front + "---" + parts[2], encoding="utf-8")


def _ingest(file, doc_id, title, version, effective_date, password):
    expected = os.getenv("INGEST_PASSWORD", "")
    if not expected:
        return "Ingestion is disabled (INGEST_PASSWORD is not configured).", False
    if not hmac.compare_digest(password or "", expected):
        return "Invalid password.", False
    if file is None:
        return "Please select a file first (max 5 MB).", False

    doc_id = (doc_id or "").strip()
    title = (title or "").strip()
    version = (version or "").strip()
    effective_date = (effective_date or "").strip()

    if not doc_id or not title or not version:
        return "doc_id, title, and version are all required.", False
    if not _is_valid_date(effective_date):
        return "Effective date must be a valid YYYY-MM-DD date.", False

    src = Path(file.name)
    suffix = src.suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return "Only .pdf, .docx, and .md files are supported.", False
    if src.stat().st_size > MAX_UPLOAD_BYTES:
        return "File exceeds the 5 MB limit.", False

    sample = Path(__file__).resolve().parent / "sample_data"
    sample.mkdir(parents=True, exist_ok=True)
    dest = sample / src.name
    shutil.copy(src, dest)

    if suffix == ".md":
        text = dest.read_text(encoding="utf-8")
        if not text.lstrip().startswith("---"):
            frontmatter = (
                f"---\n"
                f"doc_id: {doc_id}\n"
                f"title: {title}\n"
                f"version: {version}\n"
                f"effective_date: {effective_date}\n"
                f"status: active\n"
                f"---\n\n"
            )
            dest.write_text(frontmatter + text, encoding="utf-8")
        _supersede_other_md_versions(sample, doc_id, dest.name)
    else:
        registry_path = sample / "documents.json"
        registry = (
            json.loads(registry_path.read_text(encoding="utf-8"))
            if registry_path.exists()
            else {}
        )
        for meta in registry.values():
            if meta.get("doc_id") == doc_id and meta.get("status") == "active":
                meta["status"] = "superseded"
        registry[dest.name] = {
            "doc_id": doc_id,
            "title": title,
            "version": version,
            "effective_date": effective_date,
            "status": "active",
        }
        registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    reload_index()
    return f"Saved and indexed: `{dest.name}` ({doc_id} · {version}).", True


def ingest(file, doc_id, title, version, effective_date, password):
    try:
        message, ok = _ingest(file, doc_id, title, version, effective_date, password)
    except Exception as error:
        import traceback; traceback.print_exc(); print("Demo ingest failed:", repr(error), flush=True)
        return "Ingestion failed due to a server error.", gr.update(), gr.update()

    if ok:
        return (
            message,
            gr.update(choices=[ALL_DOCUMENTS] + available_doc_ids()),
            _render_header(),
        )
    return message, gr.update(), gr.update()


def _lock_ingest_ui():
    return (
        gr.update(interactive=False),  # up_file
        gr.update(interactive=False),  # up_doc
        gr.update(interactive=False),  # up_title
        gr.update(interactive=False),  # up_ver
        gr.update(interactive=False),  # up_date
        gr.update(interactive=False),  # up_pass
        gr.update(value="Ingesting…", interactive=False),  # up_btn
        "Ingesting and indexing document, please wait…",  # up_out
    )


def _unlock_ingest_ui():
    return (
        gr.update(interactive=True),   # up_file
        gr.update(interactive=True),   # up_doc
        gr.update(interactive=True),   # up_title
        gr.update(interactive=True),   # up_ver
        gr.update(interactive=True),   # up_date
        gr.update(interactive=True),   # up_pass
        gr.update(value="Ingest document", interactive=True),  # up_btn
    )


def run_preset(q, d):
    card, _ = ask(q, d, ALL_DOCUMENTS)
    return q, d, ALL_DOCUMENTS, card


EMPTY_STATE = (
    '<div class="sg-empty">'
    "Ask a question — get a citation-verified answer, or an honest 'I don't know'."
    "</div>"
)


QUERY_GUIDE = """
<div class="sg-guide">
  <div class="sg-guide-title">How to ask — specific questions get verified answers</div>
  <div class="sg-guide-grid">
    <div>
      <div class="sg-guide-head sg-guide-bad">Too vague (may abstain)</div>
      <div class="sg-guide-item">“Any travel expense provided from company side?”</div>
      <div class="sg-guide-item">“Tell me about leave.”</div>
      <div class="sg-guide-item">“What about refunds?”</div>
    </div>
    <div>
      <div class="sg-guide-head sg-guide-good">Specific (verified + cited)</div>
      <div class="sg-guide-item">“What travel expenses does the company cover?”</div>
      <div class="sg-guide-item">“How many days of annual leave do employees get?”</div>
      <div class="sg-guide-item">“What is the return window in the current refund policy?”</div>
    </div>
  </div>
  <div class="sg-guide-tip">Tip: name the exact thing you want (amount, days, deadline), pick a Document scope when you know it, and use As of date to ask about an older policy version. Hinglish works too — “Khana khane ke liye roz kitna allowance milta hai?”</div>
</div>
"""


def clear_all():
    return "", "", ALL_DOCUMENTS, EMPTY_STATE


with gr.Blocks(title="SpecGuard — Version-Aware RAG") as demo:
    header = gr.HTML(_render_header())
    with gr.Accordion("Important: How to ask — specific questions get verified answers", open=False):
        gr.HTML(QUERY_GUIDE)

    question = gr.Textbox(
        label="Question",
        placeholder="Ask anything about your active policies…",
        lines=1,
    )
    with gr.Row(elem_classes=["controls-row"]):
        as_of = gr.Textbox(
            label="As of date",
            placeholder="YYYY-MM-DD (optional)",
            lines=1,
            scale=2,
        )
        scope = gr.Dropdown(
            label="Document scope",
            choices=[ALL_DOCUMENTS] + available_doc_ids(),
            value=ALL_DOCUMENTS,
            scale=2,
        )
        btn = gr.Button("Ask", variant="primary", scale=1)
        clear_btn = gr.Button("Clear", variant="secondary", scale=1)

    gr.HTML('<div class="sg-section-label">Try an example question</div>')
    with gr.Row(equal_height=True):
        chips = [gr.Button(name, size="sm") for name, _, _ in PRESETS[:2]]
    with gr.Row(equal_height=True):
        chips += [gr.Button(name, size="sm") for name, _, _ in PRESETS[2:]]

    out = gr.HTML(EMPTY_STATE)

    btn.click(ask, [question, as_of, scope], [out, question])
    question.submit(ask, [question, as_of, scope], [out, question])
    clear_btn.click(clear_all, None, [question, as_of, scope, out])
    for chip, (_, q, d) in zip(chips, PRESETS):
        chip.click(
            lambda q=q, d=d: run_preset(q, d),
            None,
            [question, as_of, scope, out],
        )

    with gr.Accordion("Upload Document (Admin)", open=False):
        gr.Markdown("Admin password required · max 5 MB · index reloads live without restart.")
        up_file = gr.File(label="PDF / DOCX / MD")
        with gr.Row():
            up_doc = gr.Textbox(label="Document ID", placeholder="refund-policy")
            up_title = gr.Textbox(label="Title", placeholder="Refund Policy")
        with gr.Row():
            up_ver = gr.Textbox(label="Version", value="v1.0")
            up_date = gr.Textbox(label="Effective date", placeholder="YYYY-MM-DD")
        up_pass = gr.Textbox(label="Admin password", type="password")
        up_btn = gr.Button("Ingest document", variant="primary")
        up_out = gr.Markdown()
        ingest_inputs = [up_file, up_doc, up_title, up_ver, up_date, up_pass]
        up_btn.click(
            _lock_ingest_ui,
            inputs=None,
            outputs=[*ingest_inputs, up_btn, up_out],
            show_progress="hidden",
        ).then(
            ingest,
            inputs=ingest_inputs,
            outputs=[up_out, scope, header],
            show_progress="hidden",
        ).then(
            _unlock_ingest_ui,
            inputs=None,
            outputs=[*ingest_inputs, up_btn],
            show_progress="hidden",
        )

    gr.HTML(
        '<div class="sg-metrics">'
        '  <span class="sg-metric"><strong>92/100</strong> End-to-End Eval</span>'
        '  <span class="sg-metric"><strong>0/86</strong> Stale Leakage</span>'
        '  <span class="sg-metric"><strong>0.96</strong> RAGAS Faithfulness</span>'
        '  <span class="sg-metric"><strong>22</strong> Unit Tests</span>'
        '  <span class="sg-metric">Live demo uses API embeddings on Render Free Tier (512 MB); full local MiniLM + CrossEncoder + pgvector pipeline runs on main.</span>'
        '</div>'
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", 7860)),
        css=CSS,
        theme=gr.themes.Soft(primary_hue="indigo"),
    )
