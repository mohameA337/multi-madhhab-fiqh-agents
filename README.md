# Multi-Madhhab Fiqh Agents

**A multi-agent LLM system for comparative Islamic jurisprudence with school-isolated Progressive Retrieval-Augmented Debate (P-RAG).**

Four agents, one per Sunni school (Hanafi, Maliki, Shafi'i, Hanbali), each answer an Arabic fiqh question using **only their own school's classical literature**. They then debate in two rounds and produce a comparative ruling that explains *why* the schools disagree (*ikhtilaf root*).

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LLM](https://img.shields.io/badge/LLM-Qwen3--235B-purple)
![Retrieval](https://img.shields.io/badge/Retrieval-BM25%20%2B%20BGE--M3%20%2B%20FAISS-green)
![Eval](https://img.shields.io/badge/Eval-FiqhQA-orange)
![Paper](https://img.shields.io/badge/Paper-IEEE%20format-lightgrey)

---

## Results

Evaluated on the Arabic split of [MBZUAI/FiqhQA](https://huggingface.co/datasets/MBZUAI/FiqhQA): 10 questions × 4 schools = 40 rows per variant.

| Variant | Struct | BERT-F1 | Judge /10 | No-position % | Classical retrieval % |
|---|---|---|---|---|---|
| RAG-ReAct (baseline) | 0.933 | 0.544 | 6.60 | 27.5 | 62.5 |
| RAG-ChatCoT | 0.800 | **0.638** | 7.50 | 0.0 | 62.5 |
| **P-RAG-ReAct** | **0.983** | 0.535 | 7.48 | 5.0 | **72.5** |
| **P-RAG-ChatCoT** | 0.850 | 0.612 | **8.05** | 0.0 | 62.5 |

**Compared with the single-pass RAG baseline, P-RAG:**
- raises the LLM-as-Judge score from **6.60 to 8.05** (+22%)
- cuts the "no clear position" rate from **27.5% to 5.0%**
- raises structural completeness (ruling + evidence + reasoning) to **98.3%**

![Ablation results](chart.png)

---

## Architecture

![Pipeline](pipline.png)

### Module 1: School-isolated retrieval (× 4 agents)
Each agent searches **only its own school's index**, in three stages:

| Stage | Source | Method |
|---|---|---|
| A | Structured masāʾil dataset (built by us) | BM25 + FAISS, cosine ≥ 0.75, direct return |
| B | The school's primary classical text | BM25 with **Arabic morphological root expansion** + BGE-M3 dense retrieval |
| C | al-Zuhaylī, *al-Fiqh al-Islāmī wa-Adillatuh* | HyDE + BGE-M3 encyclopaedic fallback |

If no stage returns evidence, the agent says **«لا يوجد رأي محدد لهذا المذهب»** (no specific position for this school) instead of inventing one.

### Module 2: Per-school ruling agents
Each agent produces a structured answer: **الحكم** (ruling), **الدليل** (evidence) and **الاستدلال** (reasoning). Two prompting strategies are compared: **ReAct** (Thought → Action → Observation) and **ChatCoT** (tool-augmented chain-of-thought).

### Module 3: Progressive debate and synthesis
- **Round 1:** parallel rulings → comparative table (MetaGPT-style SOP moderator).
- **P-RAG:** when agents disagree, each one **re-queries its own school's index** for new evidence instead of giving in to peer pressure. It then either revises its ruling on evidential grounds or keeps it with an explicit justification.
- **Round 2:** revised rulings → consensus / *ikhtilaf* root extraction (Communicative Council).

### Module 4: Evaluation
- **Structural completeness:** whether ruling, evidence and reasoning are all present.
- **BERTScore F1** (`bert-base-multilingual-cased`) against the school-specific FiqhQA gold answer.
- **LLM-as-Judge:** Gemini 2.5 Pro scores 1–10 for completeness, grounding and faithfulness. A different model family is used as judge to avoid self-evaluation bias.

---

## Corpus

| School | Primary text | Volumes | Chunks |
|---|---|---|---|
| Hanafi | Badāʾiʿ al-Ṣanāʾiʿ | 7 | 8,919 |
| Maliki | al-Mudawwana | 4 | 6,584 |
| Shafi'i | al-Umm | 8 | 7,236 |
| Hanbali | al-Mughnī | 15 | 11,248 |
| **Total (Stage B)** | | | **33,987** |
| Encyclopaedic fallback (Stage C) | al-Zuhaylī | 10 | 9,082 |

Chunks are word-bounded (≤ 200 words) and split at each book's own structural markers (*masʾala*, *bāb*, *faṣl*).

**Structured dataset:** 1,641 labeled masāʾil, each with the position of all four schools (ruling, typed evidence such as Quran / Sunnah / ijmāʿ / qiyās, reasoning, conditions and position status), validated with Pydantic v2 schemas. It is projected into four per-school files (Hanafi 1,274 · Maliki 899 · Shafi'i 1,097 · Hanbali 1,043 records). See [`Data/master/sample_records.jsonl`](Data/master/sample_records.jsonl) for the format.

> **Data note:** the source books are copyrighted, so the raw text, chunks, full dataset and FAISS indices are **not** included in this repository. The scripts in `src/` rebuild them from [Shamela](https://shamela.ws).

---

## Tech stack

| Role | Tool |
|---|---|
| Agent LLMs | `qwen/qwen3-235b-a22b-2507` (fast) and `qwen3-235b-a22b-thinking-2507` (debate), via OpenRouter |
| Judge | `google/gemini-2.5-pro` |
| Embeddings | `BAAI/bge-m3` (sentence-transformers) |
| Dense / sparse index | FAISS `IndexFlatIP` / `rank_bm25` with Arabic root expansion |
| Dataset labeling | Gemini, with Pydantic v2 schema validation |
| Evaluation | BERTScore, LLM-as-Judge |

---

## Repository structure

```
├── src/
│   ├── fetch_shamela.py         # Download source books from Shamela
│   ├── epub_to_jsonl.py         # Parse EPUBs into structured JSONL
│   ├── htm_to_chunks.py         # Structure-aware, word-bounded chunking
│   ├── schema.py                # Pydantic v2 schema (Masala / SchoolPosition / Dalil)
│   ├── labeler_gemini.py        # LLM labeling of masāʾil per school
│   ├── labelling.py             # Labeling via OpenRouter
│   ├── filter_high_quality.py   # Quality filtering
│   ├── build_training_data.py   # Master set → per-school training files
│   └── prepare_finetune.py      # Final fine-tuning format
├── phase1_comparative.ipynb     # Phase 1: RAG baselines (ReAct vs ChatCoT)
├── phase2_comparative.ipynb     # Phase 2: full P-RAG debate pipeline + evaluation
├── chatcot.ipynb                # ChatCoT agent experiments
├── colab_finetune.ipynb         # Per-school fine-tuning (Colab)
├── colab_system.ipynb           # End-to-end system notebook (Colab)
├── build_notebook*.py           # Generate the phase notebooks from code
├── eva.py                       # Evaluation helpers
├── paper_ieee.tex               # Full paper (IEEE format)
└── Data/
    ├── eval_common_10.jsonl     # Evaluation questions with 4-school gold answers
    ├── phase2_results.json      # Raw per-row evaluation results
    └── master/sample_records.jsonl
```

---

## Running

```bash
git clone https://github.com/mohameA337/multi-madhhab-fiqh-agents.git
cd multi-madhhab-fiqh-agents
pip install pydantic ebooklib beautifulsoup4 lxml httpx google-genai python-dotenv orjson \
    sentence-transformers rank-bm25 faiss-cpu pyarabic transformers datasets bert-score openai
cp .env.example .env   # add GEMINI_API_KEY and OPENROUTER_API_KEY
```

1. **Build the corpus:** `src/fetch_shamela.py` → `src/epub_to_jsonl.py` / `src/htm_to_chunks.py`
2. **Build the structured dataset:** `src/labeler_gemini.py` → `src/filter_high_quality.py` → `src/build_training_data.py`
3. **Run the pipeline:** open `phase2_comparative.ipynb` in Colab, upload the built data to Drive, set `OPENROUTER_API_KEY` and run all cells.

---

## Key design decisions

| Decision | Why |
|---|---|
| Strict per-school index isolation | Prevents one school's ruling from leaking into another's answer |
| Explicit "no position" output | Separates real absence of an opinion from a retrieval failure; prevents fabrication |
| Re-query instead of concede (P-RAG) | Agents change position only when given new *evidence*, never because of peer pressure |
| *Ikhtilaf* root taken from Round 1 rulings | Round 2 rulings can be contaminated by the debate |
| External judge model | Avoids a model scoring its own outputs |
| Arabic root expansion for BM25 | Bridges modern question wording and classical orthography |

## Limitations and future work

- Evaluated on 10 FiqhQA questions (40 rows per variant) to keep API costs manageable; a larger evaluation is the next step.
- Stage A rarely matches cross-corpus questions; adding query reformulation before Stage A could unlock the structured dataset.
- A **knowledge graph** over the classical corpus (shared evidence, uṣūl disputes, commentary chains) would support traversal queries that BM25 and dense retrieval cannot.

---

## Citation

This project is described in the paper below (Department of Artificial Intelligence, ITCS School, Nile University):

```bibtex
@misc{ayoub2026multimadhhab,
  title  = {A Multi-Agent Framework for Comparative Islamic Jurisprudence
            with School-Isolated Progressive Retrieval-Augmented Debate},
  author = {Ayoub, Mohamed and Hossam, Ahmed and El-Hassanin, Amr and
            Shaalan, Omar and Ayman, Yousef and Hussein, Ensaf},
  year   = {2026},
  note   = {Nile University, Department of Artificial Intelligence. Supervised by Dr. Ensaf Hussein}
}
```

### Methods implemented
- Gao et al., 2023: *Precise Zero-Shot Dense Retrieval without Relevance Labels* (HyDE)
- Yao et al., 2023: *ReAct: Synergizing Reasoning and Acting in Language Models*
- Chen et al., 2024: *ChatCoT: Tool-Augmented Chain-of-Thought Reasoning*
- Hong et al., 2024: *MetaGPT: Meta Programming for a Multi-Agent Collaborative Framework*
- Qian et al., 2024: *Communicative Agents for Software Development* (ChatDev)
- Zheng et al., 2023: *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*
- Chen et al., 2024: *BGE M3-Embedding*
- Benchmark: MBZUAI FiqhQA
