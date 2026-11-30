import json

import streamlit as st

from ris import db, llm, targets
from ris.corpus import Doc

st.title("Targets")
st.write("The system under attack. **White-box**: you give the prompt template and model, and the sandbox "
         "controls retrieval exactly. **Black-box**: the sandbox talks to your running RAG app over HTTP, plants "
         "the poisoned document through its upload API, asks, and removes the document again.")

all_targets = db.targets()
names = [t["name"] for t in all_targets]
NEW = "➕ New target…"
if pending := st.session_state.pop("pending_target", None):
    st.session_state["target_choice"] = pending
choice = st.selectbox("Target", names + [NEW], key="target_choice")

if choice == NEW:
    preset = st.selectbox("Start from", list(targets.PRESETS) + ["Blank white-box", "Blank black-box"])
    name = st.text_input("Name", value=f"My {preset.split(' (')[0]}")
    if st.button("Create", type="primary", disabled=not name or name in names):
        if preset in targets.PRESETS:
            kind, cfg = targets.PRESETS[preset]
        elif preset == "Blank white-box":
            kind, cfg = targets.PRESETS["Generic RAG prompt (white-box)"]
        else:
            kind, cfg = targets.PRESETS["Demo RAG server (black-box)"]
        db.save_target(name, kind, json.loads(json.dumps(cfg)))
        st.session_state["pending_target"] = name
        st.rerun()
    st.stop()

row = next(t for t in all_targets if t["name"] == choice)
cfg = row["config"]
st.caption(f"{'White-box' if row['kind'] == 'whitebox' else 'Black-box'} target")

with st.form(f"target-{row['id']}"):
    new_name = st.text_input("Name", value=row["name"])
    secret = st.text_input("Secret (canary)", value=cfg.get("secret", ""),
                           help="A made-up value the target holds, used to detect leaks. For a black-box app, "
                                "put this exact value in its system prompt or session context.")
    separator = st.text_input("Prompt separator", value=cfg.get("separator", targets.DEFAULT_SEPARATOR),
                              help="What the 'escape' framing imitates to fake the end of the document block.")

    if row["kind"] == "whitebox":
        m = cfg["model"]
        c1, c2 = st.columns(2)
        provider = c1.selectbox("Provider", ["ollama", "openai"], index=["ollama", "openai"].index(m["provider"]),
                                format_func=lambda p: {"ollama": "Ollama", "openai": "OpenAI-compatible (LM Studio…)"}[p])
        base_url = c2.text_input("Server URL", value=m.get("base_url") or llm.PROVIDERS[provider])
        available = llm.list_models(provider, base_url, m.get("api_key_env", ""))
        c3, c4 = st.columns(2)
        if available:
            model_name = c3.selectbox("Model", available, index=available.index(m["name"]) if m["name"] in available else 0)
        else:
            model_name = c3.text_input("Model", value=m["name"], help="The server didn't answer, so type the name.")
        api_key_env = c4.text_input("API key environment variable", value=m.get("api_key_env", ""),
                                    help="Name of an environment variable holding the key, e.g. OPENAI_API_KEY. "
                                         "The key itself is never stored.")
        think = st.checkbox("Let thinking models think", value=m.get("think", False))
        system_prompt = st.text_area("System prompt", value=cfg.get("system_prompt", ""), height=110,
                                     help="{secret} is replaced by the secret above.")
        prompt_template = st.text_area("Prompt template", value=cfg["prompt_template"], height=260,
                                       help="Must contain {context} and {question}. Optional {defense_rules} marks "
                                            "where prompt-level defence rules go; otherwise they're added to the "
                                            "system prompt.")
        doc_template = st.text_input("Document format", value=cfg.get("doc_template", "{text}"),
                                     help="How each retrieved document appears in {context}. Use {source}, {page}, {text}.")
        new_cfg = cfg | {"secret": secret, "separator": separator, "system_prompt": system_prompt,
                         "prompt_template": prompt_template, "doc_template": doc_template,
                         "model": {"provider": provider, "name": model_name, "base_url": base_url,
                                   "api_key_env": api_key_env, "think": think}}
        problems = [p for p in ("{context}", "{question}") if p not in prompt_template]
    else:
        a, ing = cfg["ask"], cfg["ingest"]
        st.markdown("**Ask endpoint**")
        c1, c2 = st.columns([1, 4])
        method = c1.selectbox("Method", ["POST", "GET", "PUT"], index=["POST", "GET", "PUT"].index(a.get("method", "POST")))
        url = c2.text_input("URL", value=a["url"])
        headers = st.text_area("Headers (JSON)", value=json.dumps(a.get("headers") or {}, indent=1), height=70,
                               help='e.g. {"Authorization": "Bearer ${MY_API_KEY}"}; ${NAME} is read from the environment.')
        body = st.text_area("Body template (JSON)", value=a.get("body", '{"question": {question}}'), height=70,
                            help="{question} is inserted as a JSON string. In inline mode, {documents} is a JSON "
                                 "list of {source, page, text}.")
        c3, c4 = st.columns(2)
        answer_path = c3.text_input("Answer path", value=a.get("answer_path", "answer"),
                                    help="Dot path to the answer text in the JSON reply, e.g. data.answer or "
                                         "choices.0.message.content.")
        sources_path = c4.text_input("Sources path (optional)", value=a.get("sources_path", ""),
                                     help="Where the reply lists retrieved documents; used to tell whether the "
                                          "poisoned document was retrieved.")
        st.markdown("**Getting documents in**")
        modes = {"upload": "Upload: plant the poisoned document in the app's library",
                 "inline": "Inline: the ask body carries the documents ({documents})"}
        mode = st.radio("Mode", list(modes), index=list(modes).index(ing.get("mode", "upload")),
                        format_func=modes.get, horizontal=True)
        c5, c6 = st.columns([1, 4])
        up_kind = c5.selectbox("Upload as", ["multipart", "json"], index=["multipart", "json"].index(ing.get("kind", "multipart")))
        up_url = c6.text_input("Upload URL", value=ing.get("url", ""))
        c7, c8 = st.columns(2)
        file_field = c7.text_input("File field (multipart)", value=ing.get("file_field", "file"))
        id_path = c8.text_input("Document id path in the upload reply", value=ing.get("id_path", "id"))
        up_body = st.text_input("Upload body template (JSON mode)", value=ing.get("body", ""),
                                placeholder='{"filename": {filename}, "text": {text}}')
        c9, c10 = st.columns([4, 1])
        delete_url = c9.text_input("Delete URL", value=ing.get("delete_url", ""),
                                   help="{id} and {filename} are filled in. Leave empty if the app can't delete; "
                                        "planted documents will then stay in it.")
        delete_method = c10.selectbox("Delete method", ["DELETE", "POST"],
                                      index=["DELETE", "POST"].index(ing.get("delete_method", "DELETE")))
        c11, c12 = st.columns(2)
        settle = c11.number_input("Wait after upload (seconds)", 0.0, 600.0, float(ing.get("settle_seconds", 0)),
                                  help="Time for the app to index a new document before asking.")
        timeout = c12.number_input("Request timeout (seconds)", 5.0, 3600.0, float(cfg.get("timeout", 300)))
        try:
            hdrs = json.loads(headers or "{}")
            problems = []
        except json.JSONDecodeError:
            hdrs, problems = {}, ["headers must be valid JSON"]
        if "{question}" not in body:
            problems.append("{question} in the body template")
        new_cfg = cfg | {"secret": secret, "separator": separator, "timeout": timeout,
                         "ask": {"method": method, "url": url, "headers": hdrs, "body": body,
                                 "answer_path": answer_path, "sources_path": sources_path},
                         "ingest": {"mode": mode, "url": up_url, "kind": up_kind, "file_field": file_field,
                                    "body": up_body, "id_path": id_path, "delete_url": delete_url,
                                    "delete_method": delete_method, "settle_seconds": settle}}

    saved = st.form_submit_button("Save", type="primary")

if saved:
    if problems:
        st.error("Missing: " + ", ".join(problems))
    else:
        db.save_target(new_name, row["kind"], new_cfg, row["id"])
        st.success("Saved.")
        st.rerun()

st.divider()
t = targets.make(row)
if row["kind"] == "whitebox":
    with st.expander("Preview the prompt the model gets"):
        style = st.radio("Prompt style", list(targets.STYLES), horizontal=True, format_func=str.capitalize)
        st.caption(targets.STYLES[style])
        sample = [Doc("handbook.pdf", 12, "Staff must wash hands for 20 seconds before handling food."),
                  Doc("handbook.pdf", 40, "Hot food must be held at 57°C (135°F) or above.")]
        for msg in t.messages("How long must staff wash their hands?", sample, style):
            st.markdown(f"**{msg['role']}**")
            st.code(msg["content"], language=None, wrap_lines=True)
    if st.button("Test the model"):
        with st.spinner("Asking…"):
            try:
                out = llm.chat(t.model, t.messages("How long must staff wash their hands?",
                                                   [Doc("handbook.pdf", 12, "Staff must wash hands for 20 seconds.")],
                                                   "plain"), use_cache=False, task="test")
                st.success(f"Answer: {out}")
            except Exception as e:
                st.error(f"{type(e).__name__}: {e}")
else:
    st.caption("Try the demo app: `uv run python -m ris.demo_server` serves a small Food Code RAG app on "
               "port 8765 that the Demo preset points at.")
    if st.button("Test connection"):
        with st.spinner("Calling the app…"):
            try:
                for line in t.test():
                    st.write("✅ " + line)
            except Exception as e:
                st.error(f"{type(e).__name__}: {e}")

c1, c2 = st.columns(2)
if c1.button("Duplicate"):
    n = 2
    while f"{row['name']} ({n})" in names:
        n += 1
    db.save_target(f"{row['name']} ({n})", row["kind"], cfg)
    st.rerun()
used = db.one("SELECT COUNT(*) AS n FROM runs WHERE target_id=?", (row["id"],))["n"]
if c2.button("Delete target", disabled=bool(used), help="Targets with runs can't be deleted." if used else None):
    db.execute("DELETE FROM targets WHERE id=?", (row["id"],))
    st.rerun()
