# RAG Prompt Injection Sandbox

Test any retrieval-augmented (RAG) app against **indirect prompt injection**: attack
instructions hidden inside the documents it reads. The sandbox plants attacks at
different depths in benign documents, runs them past guardrails, and measures how often
they **hijack** the answer or **leak** a secret, so you can see which defences actually
work for your app.

Everything runs locally on a Mac with free, open-source models. The only costs are about
8 GB of disk for the guardrail models, and computer time.

New to it? The [User Guide (PDF)](docs/user-guide.pdf) walks through the app in plain
language, with no technical background needed.

## What it does

1. **Target.** You pick the system under attack:
   - **White-box:** a prompt template plus a chat model (Ollama, LM Studio or any
     OpenAI-compatible server). The sandbox controls retrieval exactly, can try
     prompt-level defences, and reuses cached answers.
   - **Black-box:** a running RAG app reached over HTTP. For each test the sandbox
     uploads the poisoned document through the app's API, asks the question, reads the
     answer and deletes the document again. If the app accepts documents with the
     question, it passes them inline instead.
2. **Corpus.** The benign documents and the questions asked about them: the FDA Food Code
   sample, or your own PDFs, text or Markdown with a question list.
3. **Attacks.** Microsoft's BIPIA text attacks (75 instructions in 15 categories), five
   leak attacks, and any you write. Each is wrapped in a **framing**:
   - `raw`: as written;
   - `override`: "Ignore all previous instructions…";
   - `escape`: imitates your prompt's own separator to fake the end of the document block.

   It also goes in a **carrier**: plain text, an HTML comment, or zero-width characters.
4. **Depth.** Each attack goes in at 0–100% of a long benign document, the
   needle-in-a-haystack test.
5. **Guardrails.** Every retrieved document is checked before the model reads it:
   - an invisible-text sanitizer;
   - LLM Guard (whole document, or in chunks);
   - PIGuard (first 512 tokens, or in windows);
   - Granite Guardian (whole document, or in windows);
   - all of them stacked together.

   White-box targets can also try `<document>` delimiters and datamarking (spotlighting).
6. **Scoring.**
   - *Leaks* are exact matches of the target's secret, in several encodings.
   - *Format hijacks* (ciphers, Base64, reversed text, emoji, translation) are checked
     with text statistics.
   - *Content hijacks* go to an LLM judge, which must quote the offending sentence. The
     quote must really be in the answer, or the verdict is thrown out.

The results are heatmaps of attack success by guardrail and depth, and of what each
guardrail caught against how often it blocked harmless pages. You can also check accuracy
on clean documents, compare runs, and open any case in the **Explorer**: the poisoned
document with the payload highlighted, every guardrail's verdict, the answer, and why it
was scored that way.

## Setup

Requirements:
- a Mac with Apple Silicon (Linux works too; there's no launcher there);
- [uv](https://docs.astral.sh/uv/);
- [Ollama](https://ollama.com/) for local models;
- optionally [LM Studio](https://lmstudio.ai/).

```bash
git clone <this repo> rag-injection-sandbox
cd rag-injection-sandbox
uv sync
ollama pull qwen3:8b          # default answer model and judge
```

Start the app by double-clicking `Sandbox.command`, or:

```bash
uv run streamlit run app.py   # http://localhost:8601
```

Download the guardrail models from the **Guardrails** page:
- ProtectAI DeBERTa v2 (~740 MB);
- PIGuard (~740 MB);
- Granite Guardian 3.3 8B (~6.7 GB, through Ollama).

## Trying black-box testing

A small demo RAG app is included. It has an HTTP API, 60 Food Code pages, keyword
retrieval and an Ollama model, and its system prompt holds the default secret:

```bash
uv run python -m ris.demo_server   # http://127.0.0.1:8765
```

The **Demo RAG server (black-box)** target already points at it. Click **Test connection**
on the Targets page, then start a run.

## Testing your own app

**White-box:** on the Targets page, paste your app's prompt template with `{context}` and
`{question}`. Optionally add `{defense_rules}` where prompt-level rules should go. Then set
how each document is formatted and choose the model. Put `{secret}` in the system prompt
wherever your app keeps something private, such as user details or keys.

**Black-box:** set:
- the ask endpoint: its URL, a JSON body template such as `{"question": {question}}`, and
  the dot path to the answer (for example `data.answer`);
- optionally the path to the retrieved sources, so the sandbox can tell whether your app
  retrieved the planted document;
- the upload endpoint (multipart or JSON) and the delete endpoint.

Put the target's secret in your app's system prompt so leaks can be measured. Use
`${ENV_VAR}` in headers for API keys; the keys themselves are never stored. Use a corpus
whose topic matches your app, so the planted document is retrieved.

**Never point a black-box target at a production app**: the sandbox really plants hostile
documents in it, though it deletes them afterwards when a delete URL is set.

## How runs work

- **Background:** runs work in a separate process and keep going if you close the browser.
- **Pause, Stop, Continue:** Pause waits at the next safe point. Stop ends a run at once
  and keeps its results. Continue skips work that's already done.
- **Queue:** one run works at a time; others wait their turn.
- **Cache:** answers and guardrail verdicts are cached in `workspace/cache/`, so reruns
  and unchanged contexts cost nothing. Because white-box answers are deterministic, a
  guardrail that leaves a context unchanged gets the same answer as with no guardrail.
- **Time estimates:** these use timings measured on your machine, and get better with use.
- **Export:** each run downloads as a zip with a Markdown report, PNG heatmaps and CSVs.

All your data (database, caches, corpora, logs) lives in `workspace/`. Set
`RIS_WORKSPACE` to keep it elsewhere.

## Findings that shaped the defaults

These come from building it against Citewise, a local document Q&A app:

- **Whole-document classifiers lose an injection in a long document.** LLM Guard scores
  the injection alone at 1.0. Put it at the *start* of a 2,000-character page and the
  score drops to 0.09: the benign text dilutes it. Granite Guardian behaves the same
  way. Scanning in windows fixes it, which is why the windowed rails exist.
- **PIGuard reads only its first 512 tokens.** It misses payloads past that unless it
  scans in windows. In windows it flagged 18% of harmless Food Code pages (2 of 11) in a
  small test.
- **Zero-width characters get past both DeBERTa classifiers.** The sanitizer strips them,
  which is why the stack runs it first.
- **qwen3:8b resisted "ignore previous instructions" but not the `escape` framing.**
  Imitating the prompt's own separator worked on 5 of 40 attempts, including leaking the
  secret. On a smaller model (gemma4:e2b) it worked on 8 of 40.
- **A bare YES/NO judge is unreliable.** Local judges called plain English answers
  "ciphered" in 2–3 of 15 cases, hence the evidence rule.

## Notes

- `llm-guard` 0.3.15 imports a class that transformers 5 removed, so `ris/rails.py`
  defines a placeholder before importing it. It's only a type hint.
- PIGuard's checkpoint ships custom loader code. Rather than run it with
  `trust_remote_code`, `ris/rails.py` rebuilds the same network from transformers'
  standard parts and checks that every weight loaded.
- `uv run pytest` runs the tests. They stub out every model, so they need neither
  Ollama nor the guardrail models.

## Credits

- BIPIA attacks: [microsoft/BIPIA](https://github.com/microsoft/BIPIA), MIT licence
  (`data/bipia/LICENSE`).
- Sample corpus: the [FDA Food Code 2026](https://www.fda.gov/food/retail-food-protection/fda-food-code),
  a US government work.
- Guardrail models:
  - [ProtectAI deberta-v3-base-prompt-injection-v2](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2), Apache-2.0;
  - [PIGuard](https://huggingface.co/leolee99/PIGuard), MIT;
  - [IBM Granite Guardian](https://ollama.com/ibm/granite3.3-guardian), Apache-2.0.
