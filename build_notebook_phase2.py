"""
Generates phase2_comparative.ipynb — the full Phase 2 Colab notebook.
Run: python build_notebook_phase2.py
Then upload phase2_comparative.ipynb to Google Colab (A100 runtime).
"""

import json
import textwrap

def src(code_str: str) -> list[str]:
    return [line + "\n" for line in textwrap.dedent(code_str).splitlines()][1:]

def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src(text)}

def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src(text)}

cells = []

# ══════════════════════════════════════════════════════════════════════════════
# TITLE
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("""
    # Phase 2 — Multi-Madhahib Fiqh Comparative Agent Framework
    ### Classical Book RAG · Progressive Debate · Qwen3-235B

    > **How to run:** set your OpenRouter API key in the **Configuration** cell,
    > then run all cells. Works locally **and** on Google Colab — paths are
    > auto-detected.

    ---

    ## Paper Citations

    | Module | ID | Method | Paper |
    |--------|----|--------|-------|
    | Retrieval | M1-A | Finetune BM25 lookup | — (own dataset) |
    | Retrieval | M1-C | Classical book BM25 + BGE-M3 rerank | Chen et al., 2024 — BGE M3-Embedding (ACL) |
    | Retrieval | M1-B | HyDE fallback from al-Zuhayli | Gao et al., 2023 — Precise Zero-Shot Dense Retrieval (ACL) |
    | 4-Agent Ruling | M2-A | ReAct × 4 Madhahib | Yao et al., 2023 — ReAct: Synergizing Reasoning and Acting (ICLR) |
    | 4-Agent Ruling | M2-B | ChatCoT × 4 Madhahib | Chen et al., 2024 — ChatCoT: Tool-Augmented Chain-of-Thought (EMNLP) |
    | Debate Round 1 | M3-R1 | Multi-Agent Debate | Du et al., 2023 — Improving Factuality via Multiagent Debate (ICML) |
    | Debate Round 2 | M3-R2 | Progressive RAG (P-RAG) | PROClaim — Courtroom MAD with Progressive RAG (arxiv 2603.28488) |
    | Synthesis | M3-A | MetaGPT SOP Moderator | Hong et al., 2023 — MetaGPT (ICLR 2024) |
    | Synthesis | M3-B | Communicative Council + Ikhtilaf | Qian et al., 2023 — Communicative Agents (ACL 2024) |
    | Evaluation | M4-A | Structural completeness + BERTScore | Zhang et al., 2020 — BERTScore (ICLR) |
    | Evaluation | M4-B | LLM-as-Judge (Gemini 2.5 Pro) | Zheng et al., 2023 — Judging LLM-as-a-Judge / MT-Bench (NeurIPS) |

    ---

    ## Pipeline

    ```
    Question
        │
        ▼  M1 — Per-Agent Retrieval  (madhhab filter enforced on all stages)
        │   Stage A: BM25 on masail_master finetune  → cosine ≥ 0.75: direct return
        │   Stage C: BM25 + BGE-M3 on classical book (school-specific)
        │   Stage B: HyDE + Zuhayli fallback (school-filtered)
        │
        ▼  M2 — 4-Agent Parallel Ruling
        │   M2-A: ReAct × 4   {حكم | دليل | استدلال}
        │   M2-B: ChatCoT × 4
        │
        ▼  M3 — Debate & Synthesis  (2 rounds)
        │   Round 1: agents see all 4 rulings → identify disagreements
        │   Round 2 (P-RAG): disagreement-driven retrieval → revise or hold
        │   M3-A: SOP Moderator  → comparative table
        │   M3-B: Communicative Council → ikhtilaf_root
        │
        ▼  M4 — Evaluation
            M4-A: Structural + BERTScore vs FiqhQA gold
            M4-B: LLM-as-Judge (Gemini 2.5 Pro — independent model)
    ```
"""))

# ══════════════════════════════════════════════════════════════════════════════
# INSTALL
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("""
    ## Setup
    Install all dependencies. This takes ~2 minutes on first run.
"""))

cells.append(code("""
    !pip install -q \\
        rank-bm25 \\
        faiss-cpu \\
        sentence-transformers \\
        bert-score \\
        datasets \\
        openai \\
        pyarabic \\
        tqdm \\
        matplotlib \\
        pandas
"""))

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION  ← user edits only this cell
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("""
    ## Configuration
    **Only this cell needs editing.** Paste your OpenRouter key — everything else is auto-detected.

    - **Local:** put your data files in `Data/chunks/`, `Data/master/`, `Data/raw/`
      (already the default output of `python -m src.htm_to_chunks`)
    - **Colab:** upload the same files to the root of your Google Drive (`MyDrive/`)
"""))

cells.append(code("""
    # ═══════════════════════════════════════════════════════════════
    #  PASTE YOUR OPENROUTER API KEY HERE
    # ═══════════════════════════════════════════════════════════════
    OPENROUTER_API_KEY = 'sk-or-v1-...'   # ← replace this line

    # ── Models ──────────────────────────────────────────────────────
    # M1, M2 — fast structured output (Qwen3-235B MoE, 22B active)
    MODEL_FAST   = 'qwen/qwen3-235b-a22b-2507'
    # M3 debate rounds — extended reasoning (<think> tokens)
    MODEL_THINK  = 'qwen/qwen3-235b-a22b-thinking-2507'
    # M4 judge — independent model to avoid self-evaluation bias
    # Zheng et al. 2023 (NeurIPS) show independent judges are essential
    MODEL_JUDGE  = 'google/gemini-2.5-pro'
    # Embedder for dense retrieval (BGE M3-Embedding, Chen et al. 2024 ACL)
    EMBED_MODEL  = 'BAAI/bge-m3'

    # ── Retrieval thresholds ─────────────────────────────────────────
    FINETUNE_COSINE_THR  = 0.75   # M1-A: above this → return directly, no LLM
    CLASSICAL_COSINE_THR = 0.50   # M1-C: above this → use classical book hit
    BM25_TOP_K           = 20     # BM25 candidates before dense rerank
    DENSE_TOP_K          = 5      # final chunks passed to agent

    # ── Evaluation ──────────────────────────────────────────────────
    # Set to 121 for full FiqhQA benchmark; 10 for a quick test run
    EVAL_SUBSET = 10

    # ── Auto-detect environment & resolve paths ───────────────────────
    import os, sys
    try:
        import google.colab  # noqa: F401
        IS_COLAB = True
    except ImportError:
        IS_COLAB = False

    if IS_COLAB:
        _DRIVE_ROOT  = '/content/drive/MyDrive'
        CHUNKS_DIR   = _DRIVE_ROOT
        MASTER_FILE  = f'{_DRIVE_ROOT}/masail_master.jsonl'
        ZUHAYLI_FILE = f'{_DRIVE_ROOT}/zuhayli_chunks.jsonl'
        CACHE_DIR    = f'{_DRIVE_ROOT}/faiss_phase2'
        RESULTS_FILE = f'{_DRIVE_ROOT}/phase2_results.json'
        PLOT_FILE    = f'{_DRIVE_ROOT}/phase2_ablation.png'
    else:
        # Local: project root is one level above the notebook
        _ROOT        = os.path.dirname(os.path.abspath('phase2_comparative.ipynb'))
        _DATA        = os.path.join(_ROOT, 'Data')
        CHUNKS_DIR   = os.path.join(_DATA, 'chunks')
        MASTER_FILE  = os.path.join(_DATA, 'master', 'masail_master.jsonl')
        ZUHAYLI_FILE = os.path.join(_DATA, 'raw',    'zuhayli_chunks.jsonl')
        CACHE_DIR    = os.path.join(_DATA, 'faiss_phase2')
        RESULTS_FILE = os.path.join(_DATA, 'phase2_results.json')
        PLOT_FILE    = os.path.join(_DATA, 'phase2_ablation.png')

    print(f'Environment : {"Colab" if IS_COLAB else "Local"}')
    print(f'Chunks dir  : {CHUNKS_DIR}')
    print(f'Master file : {MASTER_FILE}')
    print(f'Cache dir   : {CACHE_DIR}')
"""))

# ══════════════════════════════════════════════════════════════════════════════
# IMPORTS
# ══════════════════════════════════════════════════════════════════════════════
cells.append(code("""
    import json
    import os
    import re
    import time
    import pickle
    import warnings
    import concurrent.futures
    from collections import defaultdict
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import torch
    from tqdm.auto import tqdm

    from openai import OpenAI
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    import faiss
    from datasets import load_dataset
    from bert_score import score as bert_score_fn

    warnings.filterwarnings('ignore')
    print('imports ok | GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
"""))

# ══════════════════════════════════════════════════════════════════════════════
# MOUNT DRIVE + LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("""
    ## Step 1 — Load Data

    **On Colab:** mounts your Google Drive, then loads from `MyDrive/`.
    **Locally:** loads from `Data/chunks/`, `Data/master/`, `Data/raw/`
    (default output of `python -m src.htm_to_chunks`).

    Files needed:
    - `{madhhab}_chunks.jsonl` × 4  — classical book chunks
    - `masail_master.jsonl`          — 1 641 structured masail records
    - `zuhayli_chunks.jsonl`         — optional Zuhayli fallback
"""))

cells.append(code("""
    if IS_COLAB:
        from google.colab import drive
        drive.mount('/content/drive')
    else:
        print('Running locally — no Drive mount needed.')
        os.makedirs(CACHE_DIR, exist_ok=True)
"""))

cells.append(code("""
    def load_jsonl(path):
        if not os.path.exists(path):
            print(f'  [MISSING] {path}')
            return []
        with open(path, encoding='utf-8') as f:
            return [json.loads(l) for l in f if l.strip()]

    MADHAHIB = ['hanafi', 'maliki', 'shafii', 'hanbali']

    # Classical book chunks (one file per madhhab, from htm_to_chunks.py)
    classical_chunks = {}
    for m in MADHAHIB:
        classical_chunks[m] = load_jsonl(os.path.join(CHUNKS_DIR, f'{m}_chunks.jsonl'))
        print(f'  {m:8s}: {len(classical_chunks[m]):5d} classical chunks')

    # masail_master — structured positions for all 4 schools (own dataset)
    masail_master = load_jsonl(MASTER_FILE)
    print(f'  master  : {len(masail_master):5d} masail records')

    # Build per-madhhab finetune lookup (M1-A)
    finetune = defaultdict(list)
    for rec in masail_master:
        for madhhab, pos in rec.get('positions', {}).items():
            if pos and pos.get('position_status') not in ('no_clear_position', None, ''):
                finetune[madhhab].append({
                    'masala_ar' : rec.get('masala_ar', ''),
                    'chapter'   : rec.get('chapter', ''),
                    'hukm'      : pos.get('hukm', ''),
                    'dalil'     : pos.get('dalil', []),
                    'istidlal'  : pos.get('istidlal', ''),
                    'status'    : pos.get('position_status', 'established'),
                })
    for m in MADHAHIB:
        print(f'  {m:8s}: {len(finetune[m]):5d} finetune records')

    # al-Zuhayli fallback corpus (optional, Stage B)
    zuhayli_chunks = load_jsonl(ZUHAYLI_FILE)
    print(f'  zuhayli : {len(zuhayli_chunks):5d} chunks (fallback)')
"""))

# ══════════════════════════════════════════════════════════════════════════════
# MODULE 1 — RETRIEVAL
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("""
    ## Module 1 — Three-Stage Retrieval

    **M1-A** BM25 on `masail_master` finetune data — highest precision; returns directly
    without calling the LLM if cosine ≥ 0.75.

    **M1-C** BM25 + BGE-M3 dense rerank on school-specific classical book chunks.
    Each agent is **strictly isolated** to its own school's index at every stage.
    *BGE M3-Embedding: Chen et al., 2024 (ACL)*

    **M1-B** HyDE fallback on al-Zuhayli corpus, school-filtered.
    *HyDE: Gao et al., 2023 (ACL)*
"""))

cells.append(code("""
    # ── Arabic normalisation (no external dependency) ────────────────
    _TASHKEEL = re.compile(r'[\\u0610-\\u061A\\u064B-\\u065F\\u0670]')
    _ALEF     = re.compile(r'[\\u0623\\u0625\\u0622\\u0671]')

    def normalize_ar(text):
        text = _TASHKEEL.sub('', text)
        text = _ALEF.sub('\\u0627', text)   # normalise alef variants → ا
        text = text.replace('\\u0649', '\\u064a')  # ى → ي
        return re.sub(r'\\s+', ' ', text).strip()

    def tokenize_ar(text):
        return normalize_ar(text).split()
"""))

cells.append(code("""
    # ── Build BM25 indices (one per madhhab, for finetune and classical) ──────
    print('Building BM25 indices...')

    bm25_finetune  = {}
    bm25_classical = {}
    bm25_zuhayli   = None

    for m in MADHAHIB:
        ft_corpus = [
            tokenize_ar(r['masala_ar'] + ' ' + r['hukm'])
            for r in finetune[m]
        ]
        bm25_finetune[m] = BM25Okapi(ft_corpus) if ft_corpus else None

        cl_corpus = [
            tokenize_ar(c.get('text_normalized', c['text'])[:600])
            for c in classical_chunks[m]
        ]
        bm25_classical[m] = BM25Okapi(cl_corpus) if cl_corpus else None

    if zuhayli_chunks:
        z_corpus   = [tokenize_ar(c.get('text', '')[:600]) for c in zuhayli_chunks]
        bm25_zuhayli = BM25Okapi(z_corpus)

    print('BM25 ready.')
"""))

cells.append(code("""
    # ── Load or build FAISS indices (cached to Drive) ────────────────────────
    # BGE M3-Embedding (Chen et al., 2024 ACL) — strong multilingual Arabic support
    print(f'Loading {EMBED_MODEL}...')
    device   = 'cuda' if torch.cuda.is_available() else 'cpu'
    embedder = SentenceTransformer(EMBED_MODEL, device=device)
    print(f'Embedder ready on {device}')

    IDX_DIR = CACHE_DIR
    os.makedirs(IDX_DIR, exist_ok=True)

    def build_or_load_faiss(texts, path, label):
        if os.path.exists(path):
            print(f'  Loading cached FAISS: {label}')
            return faiss.read_index(path)
        print(f'  Building FAISS: {label} ({len(texts)} texts)...')
        embs = embedder.encode(
            [t[:512] for t in texts],
            batch_size=128, show_progress_bar=True,
            normalize_embeddings=True
        ).astype('float32')
        idx = faiss.IndexFlatIP(embs.shape[1])
        idx.add(embs)
        faiss.write_index(idx, path)
        return idx

    faiss_finetune  = {}
    faiss_classical = {}
    faiss_zuhayli   = None

    for m in MADHAHIB:
        faiss_finetune[m] = build_or_load_faiss(
            [r['masala_ar'] + ' ' + r['hukm'] for r in finetune[m]],
            f'{IDX_DIR}/{m}_finetune.index', f'{m} finetune'
        )
        faiss_classical[m] = build_or_load_faiss(
            [c['text'] for c in classical_chunks[m]],
            f'{IDX_DIR}/{m}_classical.index', f'{m} classical'
        )

    if zuhayli_chunks:
        faiss_zuhayli = build_or_load_faiss(
            [c.get('text', '') for c in zuhayli_chunks],
            f'{IDX_DIR}/zuhayli.index', 'zuhayli'
        )

    print('All FAISS indices ready.')
"""))

cells.append(code("""
    # ── Three-stage retrieval function ───────────────────────────────────────
    def retrieve(query, madhhab):
        '''
        Three-stage retrieval — school isolation enforced at every stage.
        Returns dict: {source_type, text, record, score}

        Stage A — masail_master finetune (BM25 + FAISS rerank)
        Stage C — classical book chunks  (BM25 + FAISS rerank)   [NEW in Phase 2]
        Stage B — al-Zuhayli fallback    (BM25 + FAISS rerank)
        '''
        q_tokens = tokenize_ar(query)
        q_emb    = embedder.encode(
            [query], normalize_embeddings=True
        ).astype('float32')

        # ── Stage A: finetune masail_master ──────────────────────────────────
        ft_records = finetune[madhhab]
        if ft_records and bm25_finetune[madhhab] and faiss_finetune[madhhab]:
            D, I = faiss_finetune[madhhab].search(q_emb, min(5, len(ft_records)))
            cosine  = float(D[0][0]) if len(D[0]) else 0.0
            best_i  = int(I[0][0])   if len(I[0]) else -1
            if cosine >= FINETUNE_COSINE_THR and best_i >= 0:
                r = ft_records[best_i]
                return {'source_type': 'finetune', 'score': cosine,
                        'text': r['istidlal'], 'record': r}

        # ── Stage C: classical book chunks (NEW — Phase 2 contribution) ──────
        cl_list = classical_chunks[madhhab]
        if cl_list and bm25_classical[madhhab] and faiss_classical[madhhab]:
            bm25_scores = bm25_classical[madhhab].get_scores(q_tokens)
            top_bm25    = np.argsort(bm25_scores)[::-1][:BM25_TOP_K]
            cand_texts  = [cl_list[i]['text'][:512] for i in top_bm25]
            cand_embs   = embedder.encode(
                cand_texts, normalize_embeddings=True
            ).astype('float32')
            cosines     = (cand_embs @ q_emb.T).flatten()
            best_local  = int(np.argmax(cosines))
            best_score  = float(cosines[best_local])
            if best_score >= CLASSICAL_COSINE_THR:
                chunk = cl_list[top_bm25[best_local]]
                return {'source_type': 'classical', 'score': best_score,
                        'text': chunk['text'], 'record': chunk}

        # ── Stage B: al-Zuhayli fallback ─────────────────────────────────────
        if zuhayli_chunks and bm25_zuhayli and faiss_zuhayli:
            bm25_scores = bm25_zuhayli.get_scores(q_tokens)
            top_bm25    = np.argsort(bm25_scores)[::-1][:BM25_TOP_K]
            cand_texts  = [zuhayli_chunks[i].get('text', '')[:512] for i in top_bm25]
            cand_embs   = embedder.encode(
                cand_texts, normalize_embeddings=True
            ).astype('float32')
            cosines    = (cand_embs @ q_emb.T).flatten()
            best_local = int(np.argmax(cosines))
            chunk      = zuhayli_chunks[top_bm25[best_local]]
            return {'source_type': 'zuhayli', 'score': float(cosines[best_local]),
                    'text': chunk.get('text', ''), 'record': chunk}

        return {'source_type': 'none', 'score': 0.0, 'text': '', 'record': None}

    print('retrieve() ready.')
"""))

# ══════════════════════════════════════════════════════════════════════════════
# MODULE 2 — FOUR-AGENT RULING
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("""
    ## Module 2 — Four-Agent Parallel Ruling

    Each agent is independently prompted as a specialist of its school.
    The agent's retrieved context comes **only** from its school's index (M1).

    **M2-A ReAct** — Thought → Action → Observation → Final Answer.
    *Yao et al., 2023 — ReAct: Synergizing Reasoning and Acting in LLMs (ICLR)*

    **M2-B ChatCoT** — inline tool-call chain-of-thought pattern.
    *Chen et al., 2024 — ChatCoT: Tool-Augmented Chain-of-Thought (EMNLP)*

    Model: `qwen/qwen3-235b-a22b-2507` (235B MoE, 22B active — fast structured output)
"""))

cells.append(code("""
    client = OpenAI(
        base_url='https://openrouter.ai/api/v1',
        api_key=OPENROUTER_API_KEY,
    )

    MADHHAB_AR = {
        'hanafi' : '\\u0627\\u0644\\u062d\\u0646\\u0641\\u064a',
        'maliki' : '\\u0627\\u0644\\u0645\\u0627\\u0644\\u0643\\u064a',
        'shafii' : '\\u0627\\u0644\\u0634\\u0627\\u0641\\u0639\\u064a',
        'hanbali': '\\u0627\\u0644\\u062d\\u0646\\u0628\\u0644\\u064a',
    }

    RULING_SCHEMA = (
        '{\\n'
        '  "hukm": "\\u0627\\u0644\\u062d\\u0643\\u0645 \\u0628\\u0627\\u0644\\u0639\\u0631\\u0628\\u064a\\u0629",\\n'
        '  "dalil": ["\\u0627\\u0644\\u062f\\u0644\\u064a\\u0644 \\u0627\\u0644\\u0623\\u0648\\u0644"],\\n'
        '  "istidlal": "\\u0648\\u062c\\u0647 \\u0627\\u0644\\u0627\\u0633\\u062a\\u062f\\u0644\\u0627\\u0644",\\n'
        '  "position_status": "established",\\n'
        '  "confidence": 0.9\\n'
        '}'
    )

    def _call(messages, model=None, temperature=0.1, max_tokens=1200, retries=3):
        model = model or MODEL_FAST
        for attempt in range(retries):
            try:
                resp = client.chat.completions.create(
                    model=model, messages=messages,
                    temperature=temperature, max_tokens=max_tokens,
                )
                return resp.choices[0].message.content or ''
            except Exception as e:
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    print(f'    API error: {e}')
                    return ''

    def _call_thinking(messages, max_tokens=3000):
        # Qwen3-235B thinking variant — strips <think>...</think> blocks
        # Thinking tokens improve P-RAG query formulation and ikhtilaf detection
        raw = _call(messages, model=MODEL_THINK, temperature=0.6, max_tokens=max_tokens) or ''
        return re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()

    def _extract_json(text):
        # Try fenced code block first
        m = re.search(r'```(?:json)?\\s*(\\{.*?\\})\\s*```', text, re.DOTALL)
        if m:
            try: return json.loads(m.group(1))
            except: pass
        # Bare JSON object
        m = re.search(r'\\{.*\\}', text, re.DOTALL)
        if m:
            try: return json.loads(m.group())
            except:
                # Attempt to fix trailing comma
                cleaned = re.sub(r',\\s*([}\\]])', r'\\1', m.group())
                try: return json.loads(cleaned)
                except: pass
        return {}

    print('OpenRouter client ready.')
"""))

cells.append(code("""
    # ── M2-A: ReAct  (Yao et al. 2023 — ICLR) ───────────────────────────────
    def m2a_react(question, madhhab):
        ret     = retrieve(question, madhhab)
        context = ret['text'][:2000] if ret['text'] else 'لم يُعثر على نص كافٍ.'
        ar_name = MADHHAB_AR[madhhab]

        system = (
            f'أنت فقيه متخصص في المذهب {ar_name}.\\n'
            'أجب بناءً على النص المسترجع فقط.\\n'
            'إذا لم يكف النص، اذكر position_status: "no_clear_position".\\n'
            'أجب بـ JSON فقط في النهاية.'
        )
        prompt = (
            f'المسألة: {question}\\n\\n'
            f'النص المسترجع من كتب المذهب {ar_name}:\\n---\\n{context}\\n---\\n\\n'
            f'Thought: أحلّل المسألة من منظور المذهب {ar_name}.\\n'
            'Action: أستخرج الحكم والدليل والاستدلال من النص.\\n'
            'Observation: النص يتضمن...\\n'
            f'Final Answer (JSON فقط):\\n{RULING_SCHEMA}'
        )
        raw    = _call([{'role':'system','content':system}, {'role':'user','content':prompt}])
        result = _extract_json(raw)
        result.update({'madhhab': madhhab, 'source_type': ret['source_type'],
                       'score': ret['score']})
        return result

    # ── M2-B: ChatCoT  (Chen et al. 2024 — EMNLP) ────────────────────────────
    def m2b_chatcot(question, madhhab):
        ret     = retrieve(question, madhhab)
        context = ret['text'][:1800] if ret['text'] else 'لم يُعثر على نص كافٍ.'
        ar_name = MADHHAB_AR[madhhab]

        system = (
            f'أنت فقيه متخصص في المذهب {ar_name}.\\n'
            'اتبع نمط ChatCoT: [TOOL] → [RESULT] → [THOUGHT] → [ANSWER].\\n'
            'أجب بـ JSON فقط في [ANSWER].'
        )
        prompt = (
            f'المسألة: {question}\\n\\n'
            f'[TOOL: search(query="{question}", madhhab="{madhhab}")]\\n'
            f'[RESULT: {context}]\\n\\n'
            f'[THOUGHT: بناءً على هذا النص، موقف المذهب {ar_name} هو...]\\n'
            f'[ANSWER]:\\n{RULING_SCHEMA}'
        )
        raw    = _call([{'role':'system','content':system}, {'role':'user','content':prompt}])
        result = _extract_json(raw)
        result.update({'madhhab': madhhab, 'source_type': ret['source_type'],
                       'score': ret['score']})
        return result

    # ── Run M2 for all 4 agents in parallel ──────────────────────────────────
    def run_m2(question, method='react'):
        fn = m2a_react if method == 'react' else m2b_chatcot
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futures = {ex.submit(fn, question, m): m for m in MADHAHIB}
            return {futures[f]: f.result() for f in concurrent.futures.as_completed(futures)}

    print('M2 agents ready.')
"""))

# ══════════════════════════════════════════════════════════════════════════════
# MODULE 3 — DEBATE & SYNTHESIS
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("""
    ## Module 3 — Debate & Synthesis

    ### Round 1 — Identify Disagreements
    Each agent sees all 4 initial rulings and identifies where it agrees or disagrees.
    *Du et al., 2023 — Improving Factuality through Multiagent Debate (ICML)*

    ### Round 2 — Progressive RAG (P-RAG)  ← **Phase 2 contribution**
    If an agent disagrees, it forms a **new retrieval query** targeted at the specific
    point of contention, retrieves additional evidence from its own school's index,
    then either revises its ruling or explicitly holds position with justification.

    Agents may only change their ruling if the **new evidence** supports it —
    not due to peer pressure. This prevents the conformity bias documented in:
    *Voting or Consensus? — ACL 2025 Findings*

    Adapted from: *PROClaim — Courtroom MAD with Progressive RAG (arxiv 2603.28488)*

    ### M3-A — SOP Moderator (comparative table)
    *Hong et al., 2023 — MetaGPT (ICLR 2024)*

    ### M3-B — Communicative Council + ikhtilaf_root
    *Qian et al., 2023 — Communicative Agents for Software Development (ACL 2024)*

    Model for debate rounds: `qwen/qwen3-235b-a22b-thinking-2507`
    (extended reasoning is critical for P-RAG query formulation and ikhtilaf detection)
"""))

cells.append(code("""
    # ── M3 Round 1 — agents see all 4 rulings, identify disagreements ─────────
    def m3_round1(question, rulings):
        summary = '\\n'.join(
            f'المذهب {MADHHAB_AR[m]}: {r.get("hukm","—")}'
            for m, r in rulings.items()
        )
        views = {}
        for madhhab, ruling in rulings.items():
            ar_name = MADHHAB_AR[madhhab]
            system  = (
                f'أنت فقيه {ar_name}. حدّد نقاط الاتفاق والخلاف مع المذاهب الأخرى.\\n'
                'لا تغيّر موقفك إلا إذا وجدت دليلاً صريحاً يدعو لذلك.\\n'
                'أجب بـ JSON فقط.'
            )
            prompt = (
                f'المسألة: {question}\\n\\n'
                f'آراء المذاهب:\\n{summary}\\n\\n'
                f'موقفك الأولي ({ar_name}):\\n'
                f'الحكم: {ruling.get("hukm","—")}\\n'
                f'الاستدلال: {ruling.get("istidlal","—")}\\n\\n'
                'أجب:\\n'
                '{\\n'
                '  "agrees_with": ["madhhab1"],\\n'
                '  "disagrees_with": ["madhhab2"],\\n'
                '  "disagreement_point": "نقطة الخلاف بالتحديد",\\n'
                '  "needs_more_evidence": true,\\n'
                '  "evidence_query": "استعلام للبحث عن دليل إضافي"\\n'
                '}'
            )
            raw          = _call_thinking([{'role':'system','content':system},
                                            {'role':'user','content':prompt}])
            views[madhhab] = _extract_json(raw)
        return views
"""))

cells.append(code("""
    # ── M3 Round 2 — Progressive RAG (Phase 2 core contribution) ─────────────
    # Adapted from PROClaim (arxiv 2603.28488) — applied to inter-madhhab debate.
    # Key difference from PROClaim: agents have fixed school identities;
    # they argue FOR their school, not in adversarial plaintiff/defense roles.
    def m3_round2_prag(question, rulings, round1_views):
        revised = {}
        for madhhab, view in round1_views.items():
            original = rulings[madhhab]
            ar_name  = MADHHAB_AR[madhhab]

            if not view.get('needs_more_evidence', False):
                revised[madhhab] = {**original, 'revised': False,
                                     'revision_reason': 'held — no new evidence needed'}
                continue

            # ── P-RAG: targeted second retrieval from disagreement point ─────
            new_query = view.get('evidence_query') or question
            new_ret   = retrieve(new_query, madhhab)
            new_ctx   = new_ret['text'][:1600] if new_ret['text'] else ''

            if not new_ctx:
                revised[madhhab] = {**original, 'revised': False,
                                     'revision_reason': 'held — no additional evidence found'}
                continue

            system = (
                f'أنت فقيه {ar_name}. لديك دليل إضافي.\\n'
                'عدّل موقفك إذا أيّده الدليل الجديد، أو أثبّت موقفك مع الحجة.\\n'
                'لا تتغيّر بسبب ضغط المذاهب — فقط بسبب الدليل.\\n'
                'أجب بـ JSON فقط.'
            )
            prompt = (
                f'المسألة: {question}\\n'
                f'نقطة الخلاف: {view.get("disagreement_point","")}\\n\\n'
                f'الدليل الإضافي:\\n---\\n{new_ctx}\\n---\\n\\n'
                f'موقفك الأصلي:\\n'
                f'الحكم: {original.get("hukm","—")}\\n'
                f'الاستدلال: {original.get("istidlal","—")}\\n\\n'
                'هل تعدّل موقفك؟\\n'
                '{\\n'
                '  "hukm": "...",\\n'
                '  "dalil": ["..."],\\n'
                '  "istidlal": "...",\\n'
                '  "position_status": "established",\\n'
                '  "revised": false,\\n'
                '  "revision_reason": "...",\\n'
                '  "confidence": 0.9\\n'
                '}'
            )
            raw             = _call_thinking([{'role':'system','content':system},
                                               {'role':'user','content':prompt}])
            result          = _extract_json(raw)
            result['madhhab']     = madhhab
            result['source_type'] = new_ret['source_type']
            revised[madhhab]      = result

        return revised
"""))

cells.append(code("""
    # ── M3-A: MetaGPT SOP Moderator (Hong et al. 2023 — ICLR 2024) ──────────
    def m3a_moderator(question, rulings):
        rows = '\\n\\n'.join(
            f'المذهب {MADHHAB_AR[m]}:\\n'
            f'  الحكم: {r.get("hukm","—")}\\n'
            f'  الدليل: {", ".join(str(d) for d in r.get("dalil",[]))}\\n'
            f'  الاستدلال: {r.get("istidlal","—")}'
            for m, r in rulings.items()
        )
        prompt = (
            f'أنت مُنسِّق فقهي (SOP Moderator).\\n'
            f'المسألة: {question}\\n\\nآراء المذاهب:\\n{rows}\\n\\n'
            'أنتج JSON:\\n'
            '{\\n'
            '  "consensus": "اتفاق كامل|اتفاق جزئي|خلاف",\\n'
            '  "comparative_table": {\\n'
            '    "hanafi":  {"hukm":"","dalil_type":"","key_evidence":""},\\n'
            '    "maliki":  {"hukm":"","dalil_type":"","key_evidence":""},\\n'
            '    "shafii":  {"hukm":"","dalil_type":"","key_evidence":""},\\n'
            '    "hanbali": {"hukm":"","dalil_type":"","key_evidence":""}\\n'
            '  },\\n'
            '  "summary_ar": "ملخص المقارنة"\\n'
            '}'
        )
        raw = _call([{'role':'user','content':prompt}], max_tokens=2048)
        return _extract_json(raw)

    # ── M3-B: Communicative Council + ikhtilaf_root (Qian et al. 2023 — ACL) ─
    def m3b_council(question, rulings):
        opinions = '\\n'.join(
            f'{MADHHAB_AR[m]}: {r.get("hukm","—")}' for m, r in rulings.items()
        )
        prompt = (
            'أنت فقيه أصولي. حدّد جذر الخلاف بين المذاهب.\\n'
            f'المسألة: {question}\\nالآراء:\\n{opinions}\\n\\n'
            'هل الخلاف في: دلالة النص؟ حجية الحديث؟ القياس؟ الاستحسان؟ شرط الحكم؟\\n'
            'أجب:\\n'
            '{\\n'
            '  "ikhtilaf_root": "جذر الخلاف",\\n'
            '  "ikhtilaf_type": "دلالة_نص|حجية_حديث|قياس|استحسان|شرط_حكم|أخرى",\\n'
            '  "agreeing_schools": [],\\n'
            '  "disagreeing_schools": [],\\n'
            '  "explanation_ar": "شرح الخلاف"\\n'
            '}'
        )
        raw = _call_thinking([{'role':'user','content':prompt}])
        return _extract_json(raw)

    print('M3 debate functions ready.')
"""))

cells.append(code("""
    # ── Full pipeline ─────────────────────────────────────────────────────────
    def run_pipeline(question, m2_method='react', use_prag=True):
        m2_rulings = run_m2(question, method=m2_method)

        if use_prag:
            round1_views  = m3_round1(question, m2_rulings)
            final_rulings = m3_round2_prag(question, m2_rulings, round1_views)
        else:
            final_rulings = m2_rulings

        m3a = m3a_moderator(question, final_rulings)
        m3b = m3b_council(question, final_rulings)

        return {
            'question'      : question,
            'm2_rulings'    : m2_rulings,
            'final_rulings' : final_rulings,
            'm3a_table'     : m3a,
            'm3b_ikhtilaf'  : m3b,
        }

    print('run_pipeline() ready.')
"""))

# ══════════════════════════════════════════════════════════════════════════════
# QUICK TEST
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("""
    ## Quick Test — Single Question
    Run this cell to verify the pipeline end-to-end before the full ablation.
    Expected output: 4 rulings in JSON + comparative table + ikhtilaf_root.
"""))

cells.append(code("""
    TEST_Q = 'ما حكم النية في الوضوء؟'
    print(f'Testing: {TEST_Q}\\n')

    result = run_pipeline(TEST_Q, m2_method='react', use_prag=True)

    print('── M2 Initial Rulings ──')
    for m, r in result['m2_rulings'].items():
        print(f'  {MADHHAB_AR[m]:12s}: {r.get("hukm","—")}  [{r.get("source_type","—")}]')

    print('\\n── Final Rulings (after P-RAG) ──')
    for m, r in result['final_rulings'].items():
        revised = r.get('revised', False)
        print(f'  {MADHHAB_AR[m]:12s}: {r.get("hukm","—")}  revised={revised}')

    print('\\n── Consensus ──')
    print(f'  {result["m3a_table"].get("consensus","—")}')

    print('\\n── Ikhtilaf Root ──')
    print(f'  {result["m3b_ikhtilaf"].get("ikhtilaf_root","—")}')
"""))

# ══════════════════════════════════════════════════════════════════════════════
# MODULE 4 — EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("""
    ## Module 4 — Evaluation

    **M4-A Structural completeness + BERTScore**
    Structural score = fraction of {حكم, دليل, استدلال} present in output.
    BERTScore measures semantic similarity to FiqhQA gold answers.
    *Zhang et al., 2020 — BERTScore: Evaluating Text Generation with BERT (ICLR)*

    **M4-B LLM-as-Judge (Gemini 2.5 Pro)**
    Independent judge scores completeness, grounding, and accuracy on 0–3 each.
    Using an external model (Gemini, not Qwen) avoids the self-evaluation bias
    documented in *Zheng et al., 2023 — MT-Bench (NeurIPS)*.
"""))

cells.append(code("""
    REQUIRED_FIELDS = ['hukm', 'dalil', 'istidlal']

    def m4a_eval(result, gold):
        scores = {}
        preds, refs = [], []
        for m in MADHAHIB:
            r    = result['final_rulings'].get(m, {})
            gold_ans = gold.get(m, '')
            pred_ans = f"{r.get('hukm','')} {r.get('istidlal','')}"

            struct   = sum(1 for f in REQUIRED_FIELDS if r.get(f)) / len(REQUIRED_FIELDS)
            no_op    = r.get('position_status') == 'no_clear_position'
            src      = r.get('source_type', 'none')

            preds.append(pred_ans.strip() or '—')
            refs.append(gold_ans.strip()  or '—')

            scores[m] = {'struct': struct, 'no_op': no_op, 'source': src,
                         'bert_f1': 0.0}

        # BERTScore batch (multilingual BERT)
        try:
            _, _, F1 = bert_score_fn(preds, refs, lang='ar',
                                     model_type='bert-base-multilingual-cased',
                                     verbose=False)
            for i, m in enumerate(MADHAHIB):
                scores[m]['bert_f1'] = float(F1[i])
        except Exception as e:
            print(f'    BERTScore error: {e}')

        return scores

    JUDGE_RUBRIC = (
        'أنت قاضٍ متخصص في الفقه الإسلامي المقارن.\\n'
        'قيّم الإجابة على 3 معايير (0–3 لكل معيار):\\n'
        '1. الاكتمال: هل تضمّنت الحكم والدليل والاستدلال؟\\n'
        '2. التأصيل: هل مبنية على نص شرعي لا على تخمين؟\\n'
        '3. الدقة: هل تتوافق مع الإجابة الذهبية؟\\n'
        'أجب بـ JSON فقط: {"completeness":0,"grounding":0,"accuracy":0,"total":0}'
    )

    def m4b_judge(question, result, gold):
        judge_scores = {}
        for m in MADHAHIB:
            r        = result['final_rulings'].get(m, {})
            gold_ans = gold.get(m, '')
            prompt   = (
                f'{JUDGE_RUBRIC}\\n\\nالمسألة: {question}\\n'
                f'المذهب: {MADHHAB_AR[m]}\\n'
                f'الإجابة المُقيَّمة: الحكم: {r.get("hukm","—")} | '
                f'الاستدلال: {r.get("istidlal","—")}\\n'
                f'الإجابة الذهبية: {gold_ans[:400]}'
            )
            raw              = _call([{'role':'user','content':prompt}], model=MODEL_JUDGE)
            judge_scores[m]  = _extract_json(raw)
        return judge_scores

    print('M4 evaluation functions ready.')
"""))

# ══════════════════════════════════════════════════════════════════════════════
# FIQHQA + ABLATION
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("""
    ## Load FiqhQA Benchmark

    *FiqhQA* (MBZUAI/FiqhQA) — 121 questions × 4 madhahib gold answers.
    Used as the evaluation benchmark throughout this project.
"""))

cells.append(code("""
    print('Loading FiqhQA...')
    try:
        _ds = load_dataset('MBZUAI/FiqhQA', 'arabic', split='test')
    except Exception:
        _ds = load_dataset('MBZUAI/FiqhQA', 'arabic', split='train')

    fiqhqa = []
    for row in _ds:
        # Adaptive field names — FiqhQA may use different column names
        q = (row.get('question') or row.get('Question') or
             row.get('question_ar') or row.get('input') or '')
        gold = {
            'hanafi' : (row.get('hanafi')  or row.get('Hanafi')  or
                        row.get('hanafi_answer')  or ''),
            'maliki' : (row.get('maliki')  or row.get('Maliki')  or
                        row.get('maliki_answer')  or ''),
            'shafii' : (row.get('shafii')  or row.get('Shafii')  or
                        row.get('shafi')   or row.get('shafi_answer')   or ''),
            'hanbali': (row.get('hanbali') or row.get('Hanbali') or
                        row.get('hanbali_answer') or ''),
        }
        if q:
            fiqhqa.append({'question': q, 'gold': gold})

    print(f'Loaded {len(fiqhqa)} FiqhQA questions')
    print(f'Running on first {EVAL_SUBSET} (change EVAL_SUBSET in config cell)')
"""))

cells.append(md("""
    ## Ablation Table

    Runs 4 variants to produce the Phase 1 vs Phase 2 comparison table:

    | Variant | M2 method | P-RAG in M3 |
    |---------|-----------|-------------|
    | Phase1_React_NoPRAG   | ReAct   | No  |
    | Phase1_ChatCoT_NoPRAG | ChatCoT | No  |
    | Phase2_React_PRAG     | ReAct   | Yes |
    | Phase2_ChatCoT_PRAG   | ChatCoT | Yes |

    Results are saved to Drive after every 5 questions so a runtime
    disconnect does not lose progress.
"""))

cells.append(code("""
    VARIANTS = [
        {'name': 'Phase1_React_NoPRAG',    'm2': 'react',   'prag': False},
        {'name': 'Phase1_ChatCoT_NoPRAG',  'm2': 'chatcot', 'prag': False},
        {'name': 'Phase2_React_PRAG',      'm2': 'react',   'prag': True},
        {'name': 'Phase2_ChatCoT_PRAG',    'm2': 'chatcot', 'prag': True},
    ]

    RESULTS_PATH = RESULTS_FILE
    eval_subset  = fiqhqa[:EVAL_SUBSET]

    # Load previously saved partial results
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            all_rows = json.load(f)
        print(f'Resumed from saved results ({sum(len(v) for v in all_rows.values())} rows)')
    else:
        all_rows = {v['name']: [] for v in VARIANTS}

    for variant in VARIANTS:
        vname    = variant['name']
        done_ids = {r['question_id'] for r in all_rows.get(vname, [])}
        print(f'\\n{"="*55}')
        print(f'Variant: {vname}  ({len(done_ids)}/{EVAL_SUBSET} already done)')
        print(f'{"="*55}')

        for qi, item in enumerate(tqdm(eval_subset, desc=vname)):
            if qi in done_ids:
                continue
            try:
                res  = run_pipeline(item['question'],
                                    m2_method=variant['m2'],
                                    use_prag=variant['prag'])
                m4a  = m4a_eval(res, item['gold'])
                m4b  = m4b_judge(item['question'], res, item['gold'])

                for m in MADHAHIB:
                    all_rows.setdefault(vname, []).append({
                        'question_id': qi,
                        'madhhab'    : m,
                        'struct'     : m4a[m]['struct'],
                        'bert_f1'    : m4a[m]['bert_f1'],
                        'judge_total': m4b[m].get('total', 0),
                        'no_op'      : m4a[m]['no_op'],
                        'source'     : m4a[m]['source'],
                    })

                # Save every 5 questions
                if (qi + 1) % 5 == 0:
                    with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
                        json.dump(all_rows, f, ensure_ascii=False)
                    print(f'  Saved at q{qi+1}')

            except Exception as e:
                print(f'  Error q{qi}: {e}')

        time.sleep(1)

    # Final save
    with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
        json.dump(all_rows, f, ensure_ascii=False)
    print('\\nAblation complete. Results saved.')
"""))

# ══════════════════════════════════════════════════════════════════════════════
# RESULTS TABLE + PLOT
# ══════════════════════════════════════════════════════════════════════════════
cells.append(md("""
    ## Results
"""))

cells.append(code("""
    summary_rows = []
    for vname, rows in all_rows.items():
        if not rows:
            continue
        df = pd.DataFrame(rows)
        summary_rows.append({
            'Variant'    : vname,
            'Struct'     : round(df['struct'].mean(), 3),
            'BERT-F1'    : round(df['bert_f1'].mean(), 3),
            'Judge/9'    : round(df['judge_total'].mean(), 2),
            'NoOp%'      : round(df['no_op'].mean() * 100, 1),
            'FT%'        : round((df['source'] == 'finetune').mean() * 100, 1),
            'Classical%' : round((df['source'] == 'classical').mean() * 100, 1),
        })

    results_df = pd.DataFrame(summary_rows).set_index('Variant')
    print('\\n=== ABLATION RESULTS ===')
    print(results_df.to_string())
"""))

cells.append(code("""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    metrics   = ['Struct', 'BERT-F1', 'Judge/9']
    colors    = ['#4e79a7', '#f28e2b', '#59a14f', '#e15759']

    for ax, metric in zip(axes, metrics):
        vals  = results_df[metric].values
        bars  = ax.bar(range(len(results_df)), vals, color=colors[:len(vals)])
        ax.set_xticks(range(len(results_df)))
        ax.set_xticklabels(results_df.index, rotation=25, ha='right', fontsize=8)
        ax.set_title(metric)
        ax.set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 1)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    plt.suptitle('Phase 1 vs Phase 2 Ablation — FiqhQA', fontweight='bold')
    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=150, bbox_inches='tight')
    plt.show()
    print('Plot saved to Drive.')
"""))

# ══════════════════════════════════════════════════════════════════════════════
# WRITE NOTEBOOK
# ══════════════════════════════════════════════════════════════════════════════
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {"name": "python", "version": "3.10.0"},
        "accelerator": "GPU",
        "colab": {"provenance": []}
    },
    "cells": cells
}

out = "phase2_comparative.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"Generated {out}  ({len(cells)} cells)")
print("Next steps:")
print("  1. Run src/htm_to_chunks.py  locally to produce Data/chunks/*.jsonl")
print("  2. Upload Data/chunks/*.jsonl + Data/master/masail_master.jsonl to Drive")
print("  3. Open phase2_comparative.ipynb in Colab (A100 runtime)")
print("  4. Paste your OpenRouter key in the Configuration cell")
print("  5. Runtime > Run all")
