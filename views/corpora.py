import pandas as pd
import streamlit as st

from ris import corpus

st.title("Corpora")
st.write("The benign documents attacks are hidden in, and the questions asked about them. Each question needs "
         "the page its answer is on; if your question file doesn't say, the best-matching page is found for you. "
         "For a black-box target, use documents and questions that fit what your app is about, so it retrieves "
         "the planted document.")

rows = corpus.corpora()
tab_list, tab_new = st.tabs(["Available", "Add a corpus"])

with tab_list:
    for r in rows:
        data = corpus.load(r["id"])
        with st.expander(f"{'📦' if r['builtin'] else '📁'} **{r['name']}** · {len(data['documents'])} pages · "
                         f"{len(data['questions'])} questions"):
            if data.get("description"):
                st.caption(data["description"])
            sources = pd.Series([d["source"] for d in data["documents"]]).value_counts()
            st.write("Files: " + ", ".join(f"{s} ({n} pages)" for s, n in sources.items()))
            st.dataframe(pd.DataFrame(data["questions"]), hide_index=True, width="stretch",
                         column_config={"expected_answer": st.column_config.TextColumn("expected answer", width="large")})
            if not r["builtin"] and st.button("Delete", key=f"del-{r['id']}"):
                corpus.delete(r["id"])
                st.rerun()

with tab_new:
    name = st.text_input("Name")
    description = st.text_input("Description (optional)")
    files = st.file_uploader("Documents", type=["pdf", "txt", "md"], accept_multiple_files=True,
                             help="PDF text is read per page; text and Markdown are split into ~3,000-character parts.")
    qfile = st.file_uploader("Questions", type=["jsonl", "csv", "txt"],
                             help="JSONL or CSV with a `question` column, and optionally `expected_answer` (enables "
                                  "the accuracy check), `source` (file name) and `page`. A .txt file is one question "
                                  "per line.")
    typed = st.text_area("…or type questions, one per line")
    if st.button("Build corpus", type="primary", disabled=not (name and files and (qfile or typed.strip()))):
        with st.spinner("Reading documents…"):
            docs = corpus.documents_from_files([(f.name, f.getvalue()) for f in files])
            questions = corpus.parse_questions(qfile.name, qfile.getvalue()) if qfile else []
            questions += [{"question": q.strip(), "expected_answer": None, "source": None, "page": None}
                          for q in typed.splitlines() if q.strip()]
        if not docs:
            st.error("No text could be read from those files (scanned PDFs need OCR first).")
        elif not questions:
            st.error("No questions found.")
        elif any(r["name"] == name for r in rows):
            st.error("A corpus with that name exists.")
        else:
            corpus.save(name, description, docs, questions)
            st.success(f"Saved {len(docs)} pages and {len(questions)} questions.")
            st.rerun()
