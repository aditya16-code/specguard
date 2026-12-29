"""SpecGuard live demo — clean, serious UI (Stripe Docs / Linear style)."""
import gradio as gr

from app.generation import answer_question

CSS = """
body, .gradio-container { font-family: Inter, system-ui, sans-serif !important; background:#0f172a !important; color:#e2e8f0 !important; }
.gradio-container { max-width: 780px !important; margin: 0 auto !important; padding: 32px 20px !important; }
.gradio-container .block { border-radius: 12px !important; }
h1 { font-size: 28px; letter-spacing: -0.5px; }
.pill { display:inline-block; padding:2px 10px; border-radius:999px; font-size:12px;
        font-family: ui-monospace, monospace; margin-right:6px; }
.pill-green { background:#e6f4ea; color:#137333; }
.pill-amber { background:#fef7e0; color:#b06000; }
.pill-slate { background:#eef1f6; color:#3c4a63; }
.evidence { border-left:3px solid #4f46e5; background:#f1f5f9; color:#1e293b; padding:10px 14px;
            font-family: ui-monospace, monospace; font-size:13px; margin-top:10px; }
.gradio-container label { background: transparent !important; color:#64748b !important; }
.gradio-container a { color:#93c5fd !important; }
.footer { color:#8a94a6; font-size:12px; text-align:center; margin-top:24px;
          font-family: ui-monospace, monospace; }
"""

PRESETS = [
    ("Return window (v2.0)", "What is the return window?", ""),
    ("Return window (as of 2025-06-01)", "What is the return window?", "2025-06-01"),
    ("Hinglish allowance query", "Khana khane ke liye roz kitna allowance milta hai?", ""),
    ("CEO salary (abstain test)", "What is the salary of the CEO?", ""),
]


def ask(question, as_of):
    if not question.strip():
        return "Ek sawaal likho, ya neeche demo chip dabao."
    result = answer_question(question.strip(), as_of=as_of.strip() or None)
    verified = result.get("verified")
    pill = ('<span class="pill pill-green">VERIFIED</span>' if verified
            else '<span class="pill pill-amber">ABSTAINED</span>')
    if result.get("version"):
        pill += f'<span class="pill pill-slate">{result.get("doc_id","")} · {result["version"]}</span>'
    html = f"{pill}<h3 style='margin:10px 0'>{result.get('answer','')}</h3>"
    for c in result.get("citations") or []:
        html += (f'<div class="evidence">“{c.get("quote","")}”'
                 f'<br><span style="color:#8a94a6">— {c.get("section","")}, {c.get("version","")}</span></div>')
    return html


def ingest(file, doc_id, title, version, effective_date, password):
    import hmac, json, os, shutil
    from pathlib import Path
    expected = os.getenv("INGEST_PASSWORD", "")
    if not expected or not hmac.compare_digest(password or "", expected):
        return "Galat password."
    if file is None:
        return "File chuno pehle (max 5 MB)."
    if Path(file.name).stat().st_size > 5 * 1024 * 1024:
        return "File 5 MB se badi hai."
    sample = Path(__file__).resolve().parent / "sample_data"
    dest = sample / Path(file.name).name
    shutil.copy(file.name, dest)
    registry_path = sample / "documents.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {}
    registry[dest.name] = {"doc_id": doc_id, "title": title, "version": version,
                           "effective_date": effective_date, "status": "active"}
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    from app.retrieval import reload_index
    reload_index()
    return f"Save aur index ho gaya: {dest.name} ({doc_id} {version})."


with gr.Blocks(title="SpecGuard", css=CSS, theme=gr.themes.Soft(primary_hue="indigo")) as demo:
    gr.Markdown("# SpecGuard\nVersion-aware, citation-grounded policy QA · [GitHub](https://github.com/aditya16-code/specguard)")
    question = gr.Textbox(label="Question", placeholder="What is the return window?", lines=1)
    with gr.Row():
        as_of = gr.Textbox(label="As of date (optional)", placeholder="Current / Latest — or 2025-06-01")
        btn = gr.Button("Ask", variant="primary")
    with gr.Row(equal_height=True):
        chips = [gr.Button(name, size="sm") for name, _, _ in PRESETS[:2]]
    with gr.Row(equal_height=True):
        chips += [gr.Button(name, size="sm") for name, _, _ in PRESETS[2:]]
    out = gr.HTML("<p style='color:#64748b'>Ask a question — get a citation-verified answer, or an honest 'I don't know'.</p>")
    btn.click(ask, [question, as_of], out)
    for chip, (_, q, d) in zip(chips, PRESETS):
        chip.click(lambda q=q, d=d: (q, d, ask(q, d)), None, [question, as_of, out])
    with gr.Accordion("Upload (Admin)", open=False):
        gr.Markdown("Password required · max 5 MB · index live update hota hai, restart nahi.")
        up_file = gr.File(label="PDF / DOCX / MD")
        up_doc = gr.Textbox(label="doc_id")
        up_title = gr.Textbox(label="Title")
        up_ver = gr.Textbox(label="Version", value="v1.0")
        up_date = gr.Textbox(label="Effective date (YYYY-MM-DD)")
        up_pass = gr.Textbox(label="Password", type="password")
        up_btn = gr.Button("Ingest")
        up_out = gr.Markdown()
        up_btn.click(ingest, [up_file, up_doc, up_title, up_ver, up_date, up_pass], up_out)
    gr.HTML('<div class="footer">92/100 Eval · 0/86 Stale Leakage · RAGAS Faithfulness 0.96 · 19 Unit Tests</div>')

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
