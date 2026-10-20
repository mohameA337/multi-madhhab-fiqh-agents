"""
Generates phase1_comparative.ipynb
Run: python build_notebook.py
"""
import json, textwrap

def src(code_str):
    """Split a multiline code string into a list of lines for notebook source."""
    return [line + "\n" for line in textwrap.dedent(code_str).splitlines()][1:]

def md(text): return {"cell_type":"markdown","metadata":{},"source": src(text)}
def code(text): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source": src(text)}

cells = []

# ---------------------------------------------------------------------------
# TITLE
# ---------------------------------------------------------------------------
cells.append(md("""
    # Phase 1: Multi-Madhahib Fiqh Comparative Agent Framework
    ### Four-Madhhab Parallel Agents — Pipeline Comparative Study

    **Corpus:** Scraped from al-Zuhayli, *al-Fiqh al-Islami wa-Adillatuh* (one chunk per Mabhath)
    **Eval benchmark:** MBZUAI/FiqhQA (121 questions × 4 madhahib gold answers)

    | Module | ID | Method | Paper |
    |--------|----|--------|-------|
    | Retrieval | M1-A | Per-Madhhab Finetune Lookup | — |
    | Retrieval | M1-B | HyDE from Zuhayli Chunks | Gao et al., 2023 — ACL |
    | 4-Agent Ruling | M2-A | ReAct × 4 Madhahib | Yao et al., 2023 — ICLR |
    | 4-Agent Ruling | M2-B | ChatCoT × 4 Madhahib | Chen et al., 2024 |
    | Debate & Synthesis | M3-A | MetaGPT SOP Moderator | Hong et al., 2023 — ICLR |
    | Debate & Synthesis | M3-B | Communicative Council + Ikhtilaf | Qian et al., 2023 — ACL |
    | Evaluation | M4-A | Structural + BERTScore | automated |
    | Evaluation | M4-B | LLM-as-Judge | Zheng et al., 2023 — NeurIPS |

    ---
    ## Pipeline
    ```
    Query
      |
      v
    MODULE 1 - RETRIEVAL (per madhhab)
      M1-A: Search own finetune JSONL first  (primary, structured)
      M1-B: HyDE from Zuhayli chunks         (fallback)
      -> 4 separate contexts, one per madhhab
      |
      v
    MODULE 2 - 4-AGENT PARALLEL RULING
      M2-A: ReAct  x 4 madhahib  (Thought / Action / Observation traces)
      M2-B: ChatCoT x 4 madhahib (inline tool-call pattern)
      -> 4 structured rulings  [hukm | dalil | istidlal]
         or explicit "no opinion" if madhhab has no position
      |
      v
    MODULE 3 - DEBATE & SYNTHESIS
      M3-A: MetaGPT SOP Moderator (structured cross-madhhab review)
      M3-B: Communicative Council (agents see each other, ikhtilaf_root detected)
      |
      v
    MODULE 4 - EVALUATION
      M4-A: Structural completeness + BERTScore vs FiqhQA gold
      M4-B: LLM-as-Judge rubric (completeness / grounding / accuracy)
    ```
"""))

# ---------------------------------------------------------------------------
# CELL: Colab A100 setup + Drive mount
# ---------------------------------------------------------------------------
cells.append(md("## Environment Setup — Google Colab A100"))
cells.append(code("""
    from google.colab import drive
    drive.mount('/content/drive')

    import torch
    print(f"GPU  : {torch.cuda.get_device_name(0)}")
    print(f"VRAM : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"CUDA : {torch.version.cuda}")
"""))

# ---------------------------------------------------------------------------
# CELL: Install
# ---------------------------------------------------------------------------
cells.append(code("""
    # FlashAttention-2 must be installed before transformers loads the model
    !pip install -q flash-attn --no-build-isolation
    !pip install -q -U faiss-cpu pyarabic sentence-transformers \\
        transformers huggingface_hub accelerate datasets bert-score
"""))

# ---------------------------------------------------------------------------
# CELL: Imports + Arabic utilities
# ---------------------------------------------------------------------------
cells.append(md("## Setup: Imports & Arabic Text Utilities"))
cells.append(code("""
    import json, re, gc, time, random
    import numpy as np
    import pandas as pd
    import faiss
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import pyarabic.araby as araby

    def clean_arabic(text: str) -> str:
        if not isinstance(text, str): return ''
        text = araby.strip_tashkeel(text)
        text = araby.strip_tatweel(text)
        text = re.sub('[\\u0625\\u0623\\u0622\\u0627]', '\\u0627', text)  # alef variants
        text = re.sub('[^\\w\\s]', '', text)
        return re.sub(r'\\s+', ' ', text).strip()

    # Madhhab Arabic keyword sets for "does this chunk mention my school?"
    MADHHAB_KEYWORDS = {
        'hanafi':  ['\\u0627\\u0644\\u062d\\u0646\\u0641\\u064a\\u0629', '\\u0627\\u0644\\u062d\\u0646\\u0641\\u064a',
                    '\\u0623\\u0628\\u0648 \\u062d\\u0646\\u064a\\u0641\\u0629', '\\u0645\\u0630\\u0647\\u0628 \\u0627\\u0644\\u062d\\u0646\\u0641\\u064a\\u0629'],
        'maliki':  ['\\u0627\\u0644\\u0645\\u0627\\u0644\\u0643\\u064a\\u0629', '\\u0627\\u0644\\u0645\\u0627\\u0644\\u0643\\u064a',
                    '\\u0645\\u0627\\u0644\\u0643', '\\u0645\\u0630\\u0647\\u0628 \\u0627\\u0644\\u0645\\u0627\\u0644\\u0643\\u064a\\u0629'],
        'shafii':  ['\\u0627\\u0644\\u0634\\u0627\\u0641\\u0639\\u064a\\u0629', '\\u0627\\u0644\\u0634\\u0627\\u0641\\u0639\\u064a',
                    '\\u0645\\u0630\\u0647\\u0628 \\u0627\\u0644\\u0634\\u0627\\u0641\\u0639\\u064a\\u0629'],
        'hanbali': ['\\u0627\\u0644\\u062d\\u0646\\u0627\\u0628\\u0644\\u0629', '\\u0627\\u0644\\u062d\\u0646\\u0628\\u0644\\u064a',
                    '\\u0623\\u062d\\u0645\\u062f', '\\u0645\\u0630\\u0647\\u0628 \\u0627\\u0644\\u062d\\u0646\\u0627\\u0628\\u0644\\u0629'],
    }

    MADHHAB_AR = {
        'hanafi': '\\u0627\\u0644\\u062d\\u0646\\u0641\\u064a',
        'maliki': '\\u0627\\u0644\\u0645\\u0627\\u0644\\u0643\\u064a',
        'shafii': '\\u0627\\u0644\\u0634\\u0627\\u0641\\u0639\\u064a',
        'hanbali': '\\u0627\\u0644\\u062d\\u0646\\u0628\\u0644\\u064a',
    }

    print("Utilities ready.")
"""))

# ---------------------------------------------------------------------------
# CELL: Dataset loading
# ---------------------------------------------------------------------------
cells.append(md("## Data Loading\n\nLoads four sources:\n1. `zuhayli_chunks.jsonl` — RAG corpus (al-Zuhayli, one chunk per Mabhath)\n2. `masail_master.jsonl` — labeled masail with per-madhhab positions\n3. `train_{madhhab}.jsonl` × 4 — per-madhhab finetune files (primary retrieval source)\n4. `MBZUAI/FiqhQA` — external evaluation benchmark"))
cells.append(code("""
    # -- Google Drive paths (upload your files here) ----------------------
    DRIVE = '/content/drive/MyDrive'
    CHUNKS_PATH = f'{DRIVE}/zuhayli_chunks.jsonl'
    MASAIL_PATH = f'{DRIVE}/masail_master.jsonl'
    FT_PATHS = {
        'hanafi':  f'{DRIVE}/train_hanafi.jsonl',
        'maliki':  f'{DRIVE}/train_maliki.jsonl',
        'shafii':  f'{DRIVE}/train_shafii.jsonl',
        'hanbali': f'{DRIVE}/train_hanbali.jsonl',
    }

    # -- RAG corpus: al-Zuhayli chunks ------------------------------------
    chunks = []
    with open(CHUNKS_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            chunks.append(json.loads(line))
    df = pd.DataFrame(chunks).fillna('')
    df['cleaned'] = df['text'].apply(clean_arabic)
    df = df[df['cleaned'].str.len() > 30].reset_index(drop=True)
    print(f"Zuhayli chunks  : {len(df)}")

    # -- Labeled masail --------------------------------------------------
    masail = []
    with open(MASAIL_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            masail.append(json.loads(line))
    print(f"Masail master   : {len(masail)}")

    # -- Per-madhhab finetune files (primary retrieval) ------------------
    ft_data = {}
    for madhhab, path in FT_PATHS.items():
        rows = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                rows.append(json.loads(line))
        ft_data[madhhab] = rows
        print(f"  Finetune {madhhab:<8}: {len(rows)} records")

    # -- FiqhQA benchmark ------------------------------------------------
    from datasets import load_dataset
    fiqhqa = load_dataset('MBZUAI/FiqhQA', split='train').to_pandas().fillna('')
    FIQHQA_COLS = {
        'hanafi': 'hanafi_ans', 'maliki': 'maliki_ans',
        'shafii': 'shafeii_ans', 'hanbali': 'hanbali_ans',
    }
    EVAL_SET = fiqhqa[['question_ar', 'hanafi_ans', 'maliki_ans',
                        'shafeii_ans', 'hanbali_ans', 'Agreement']].to_dict('records')
    print(f"FiqhQA          : {len(EVAL_SET)} questions")
    print(f"Sample Q        : {EVAL_SET[0]['question_ar']}")
"""))

# ---------------------------------------------------------------------------
# CELL: Corpus validation
# ---------------------------------------------------------------------------
cells.append(md("## Corpus Validation"))
cells.append(code("""
    token_lens = df['cleaned'].apply(lambda t: len(t.split()))
    print("=== al-Zuhayli Chunk Quality ===")
    print(f"Total chunks          : {len(df)}")
    print(f"With chapter label    : {(df['chapter'] != '').sum()}")
    print(f"With subchapter label : {(df['subchapter'] != '').sum()}")
    print(f"Token length mean/p50/p90 : "
          f"{token_lens.mean():.0f} / {np.percentile(token_lens,50):.0f} / "
          f"{np.percentile(token_lens,90):.0f}")
    print(f"Volumes covered : {sorted(df['volume'].unique())}")

    good = df[df['subchapter'].str.len() > 5].head(2)
    print("\\n=== Sample Chunks ===")
    for _, row in good.iterrows():
        print(f"  [{row['chapter'][:60]}]")
        print(f"   > {row['subchapter'][:60]}")
        print(f"   p.{row['page_range']} | ~{len(row['text'].split())} tokens")
        print(f"   {row['text'][:200]}...\\n")

    print("=== Finetune File Sample ===")
    sample = ft_data['shafii'][0]
    print(f"  instruction : {sample['instruction']}")
    out = sample['output']
    if isinstance(out, str): out = json.loads(out)
    print(f"  hukm        : {out.get('hukm','')}")
    print(f"  madhhab     : {sample['metadata']['madhhab']}")
"""))

# ---------------------------------------------------------------------------
# MODULE 1 — RETRIEVAL
# ---------------------------------------------------------------------------
cells.append(md("""
    ---
    ## Module 1 — Per-Madhhab Retrieval

    Each madhhab agent uses **two-stage retrieval** — its own finetune file first,
    the Zuhayli chunks as fallback. This ensures each agent sees only its school's
    evidence and can honestly say "no opinion" when appropriate.

    ### M1-A: Finetune-First Lookup
    Search the madhhab's own `train_{madhhab}.jsonl` by question similarity (BM25).
    If a matching record is found (score ≥ threshold) return the structured
    `hukm / dalil / istidlal` directly — no LLM generation needed.

    ### M1-B: HyDE from Zuhayli Chunks (Fallback)
    > **Paper:** Gao et al. (2023). *Precise Zero-Shot Dense Retrieval without
    > Relevance Labels.* ACL 2023.
    >
    > Generate a hypothetical answer, embed it, retrieve from the Zuhayli corpus.
    > Then check whether the retrieved chunk mentions the agent's madhhab.
    > If not → "no opinion" signal.
"""))

cells.append(code("""
    # Build BGE-M3 dense index over Zuhayli chunks (shared across all agents)
    print("Loading BGE-M3 embedder...")
    embedder = SentenceTransformer('BAAI/bge-m3')

    print("Encoding al-Zuhayli corpus (~1 min)...")
    corpus_emb = embedder.encode(
        df['cleaned'].tolist(),
        convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True,
    ).astype('float32')
    dim = corpus_emb.shape[1]
    dense_index = faiss.IndexFlatIP(dim)
    dense_index.add(corpus_emb)
    print(f"Dense index: {dense_index.ntotal} chunks, dim={dim}")

    # Also build per-madhhab BM25 indices over finetune instructions
    try:
        from rank_bm25 import BM25Okapi
        HAS_BM25 = True
    except ImportError:
        HAS_BM25 = False

    ft_bm25 = {}
    if HAS_BM25:
        for madhhab, rows in ft_data.items():
            tokenised = [clean_arabic(r['instruction']).split() for r in rows]
            ft_bm25[madhhab] = BM25Okapi(tokenised)
        print("BM25 indices built for 4 madhahib.")
    else:
        print("rank_bm25 not installed — will use embedding similarity for finetune lookup.")
"""))

cells.append(code("""
    # ================================================================
    # M1-A: Finetune lookup (BM25 or embedding similarity)
    # ================================================================
    def lookup_finetune(question: str, madhhab: str, top_k: int = 1,
                        min_score: float = 3.0):
        \"\"\"M1-A: Search the madhhab's own finetune file.
        Returns structured dict {hukm, dalil, istidlal} or None.\"\"\"
        rows = ft_data[madhhab]
        if not rows:
            return None

        q_clean = clean_arabic(question).split()

        if HAS_BM25 and madhhab in ft_bm25:
            scores = ft_bm25[madhhab].get_scores(q_clean)
            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])
        else:
            # Fallback: embedding similarity over finetune instructions
            q_emb = embedder.encode([clean_arabic(question)],
                                    convert_to_numpy=True,
                                    normalize_embeddings=True).astype('float32')
            ft_texts = [clean_arabic(r['instruction']) for r in rows]
            ft_emb = embedder.encode(ft_texts, convert_to_numpy=True,
                                     normalize_embeddings=True).astype('float32')
            sims = (ft_emb @ q_emb.T).flatten()
            best_idx = int(np.argmax(sims))
            best_score = float(sims[best_idx]) * 10  # scale to ~BM25 range

        if best_score < min_score:
            return None  # not found

        record = rows[best_idx]
        out = record['output']
        if isinstance(out, str):
            try: out = json.loads(out)
            except: out = {}
        return {
            'hukm':      out.get('hukm', ''),
            'dalil':     out.get('dalil', []),
            'istidlal':  out.get('istidlal', ''),
            'source':    'finetune',
            'match_q':   record['instruction'],
            'score':     best_score,
        }

    # ================================================================
    # M1-B: HyDE fallback + madhhab presence check
    # ================================================================
    def retrieve_dense(query: str, top_k: int = 3) -> list:
        \"\"\"Dense retrieval from Zuhayli chunks.\"\"\"\n        q_emb = embedder.encode([clean_arabic(query)], convert_to_numpy=True,
                                    normalize_embeddings=True).astype('float32')
        scores, idxs = dense_index.search(q_emb, top_k)
        return [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if i != -1]

    def get_context(hits: list, n_chars: int = 500) -> str:
        \"\"\"Build context string from chunk hits with chapter/subchapter header.\"\"\"\n        parts = []
        for idx, score in hits:
            row = df.iloc[idx]
            header = (row['subchapter'] or row['chapter'])[:60]
            parts.append(f"[{header}]\\n{row['text'][:n_chars]}")
        return "\\n\\n---\\n\\n".join(parts)

    def chunk_mentions_madhhab(text: str, madhhab: str) -> bool:
        \"\"\"Check whether a chunk contains any reference to this madhhab.\"\"\"\n        return any(kw in text for kw in MADHHAB_KEYWORDS[madhhab])

    def retrieve_for_madhhab(question: str, madhhab: str, llm_fn=None) -> dict:
        \"\"\"Full two-stage retrieval for one madhhab agent.

        Stage 1: look up finetune file (structured, direct).
        Stage 2: HyDE from Zuhayli chunks + madhhab presence check.
        Returns dict with keys: context_text, source, found (bool).
        \"\"\"
        # Stage 1 — finetune lookup
        ft_result = lookup_finetune(question, madhhab)
        if ft_result and ft_result['hukm']:
            structured = (
                f"[الحكم]: {ft_result['hukm']}\\n"
                f"[الاستدلال]: {ft_result['istidlal']}\\n"
                f"[المصدر]: {ft_result['match_q']} (finetune)"
            )
            return {'context_text': structured, 'source': 'finetune',
                    'ft_result': ft_result, 'found': True}

        # Stage 2 — HyDE from chunks
        hyp_context = ''
        if llm_fn:
            hyp_msgs = [
                {'role': 'system',
                 'content': f'اكتب جملتين فقط تصف ما يقوله {MADHHAB_AR[madhhab]} في هذه المسألة.'},
                {'role': 'user', 'content': question},
            ]
            hypothesis = llm_fn(hyp_msgs, max_new_tokens=80, temp=0.4)
            q_for_search = clean_arabic(hypothesis)
        else:
            q_for_search = clean_arabic(question)

        q_emb = embedder.encode([q_for_search], convert_to_numpy=True,
                                normalize_embeddings=True).astype('float32')
        scores, idxs = dense_index.search(q_emb, 5)
        hits = [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if i != -1]

        # Filter to chunks that mention this madhhab
        madhhab_hits = [(i, s) for i, s in hits if chunk_mentions_madhhab(df.iloc[i]['text'], madhhab)]

        if not madhhab_hits:
            # No chunk mentions this madhhab for this question
            return {'context_text': '', 'source': 'not_found', 'found': False}

        context = get_context(madhhab_hits[:2], n_chars=500)
        return {'context_text': context, 'source': 'chunks', 'found': True}

    # Smoke-test
    TEST_Q = '\\u0645\\u0627 \\u062d\\u0643\\u0645 \\u062e\\u0631\\u0648\\u062c \\u0627\\u0644\\u062f\\u0645 \\u0628\\u0627\\u0644\\u0646\\u0633\\u0628\\u0629 \\u0644\\u0646\\u0642\\u0636 \\u0627\\u0644\\u0648\\u0636\\u0648\\u0621\\u061f'
    for mdb in ['hanafi', 'maliki', 'shafii', 'hanbali']:
        r = lookup_finetune(TEST_Q, mdb)
        status = f"FOUND (score={r['score']:.1f})" if r else "not in finetune"
        print(f"  {mdb:<8}: {status}")
"""))

# ---------------------------------------------------------------------------
# LLM LOADING
# ---------------------------------------------------------------------------
cells.append(md("## LLM: Qwen3-8B-Instruct (full bfloat16, FlashAttention-2)"))
cells.append(code("""
    MODEL_ID = 'Qwen/Qwen3-8B-Instruct'

    print("Loading tokeniser...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    print("Loading Qwen3-8B (bfloat16, FlashAttention-2, no quantization)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        attn_implementation='flash_attention_2',
    )
    model.eval()
    print(f"VRAM used: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    def llm_generate(messages: list, max_new_tokens: int = 400,
                     temp: float = 0.2, thinking: bool = False) -> str:
        \"\"\"Generate with Qwen3-8B.
        thinking=True enables the chain-of-thought <think>...</think> mode.
        The thinking trace is stripped; only the final answer is returned.
        \"\"\"
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=thinking,
        )
        inputs = tokenizer(prompt, return_tensors='pt').to('cuda')
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                temperature=temp, do_sample=(temp > 0),
            )
        full = tokenizer.decode(out[0][inputs.input_ids.shape[1]:],
                                skip_special_tokens=True)
        del inputs, out
        gc.collect(); torch.cuda.empty_cache()
        if '<think>' in full and '</think>' in full:
            answer = full.split('</think>')[-1].strip()
            return answer if answer else full
        return full

    def run_role(system: str, user: str, max_tokens: int = 400) -> str:
        msgs = [{'role': 'system', 'content': system},
                {'role': 'user',   'content': user}]
        return llm_generate(msgs, max_new_tokens=max_tokens, temp=0.2)

    print("Model ready.")
"""))

# ---------------------------------------------------------------------------
# MODULE 2 — 4-AGENT PARALLEL RULING
# ---------------------------------------------------------------------------
cells.append(md("""
    ---
    ## Module 2 — Four-Madhhab Parallel Ruling

    **Both methods run all four madhhab agents on every question.**
    Each agent retrieves only its own school's evidence (finetune first, chunks fallback).
    If no evidence found → the agent explicitly says "no opinion".

    ### M2-A: ReAct × 4 Madhahib
    > **Paper:** Yao et al. (2023). *ReAct: Synergizing Reasoning and Acting.*  ICLR 2023.
    > Explicit Thought → Action (Retrieve) → Observation traces per agent.

    ### M2-B: ChatCoT × 4 Madhahib
    > **Paper:** Chen et al. (2024). *ChatCoT: Tool-Augmented Chain-of-Thought.*
    > Few-shot exemplar in conversation history primes the TOOL_CALL pattern.
"""))

cells.append(code("""
    # ================================================================
    # M2-A: ReAct agent (single madhhab)
    # ================================================================
    NO_OPINION_MSG = (
        "[\\u0644\\u0627 \\u0631\\u0623\\u064a]: "
        "\\u0644\\u0627 \\u064a\\u0648\\u062c\\u062f \\u0631\\u0623\\u064a "
        "\\u0645\\u062d\\u062f\\u062f \\u0644\\u0647\\u0630\\u0627 "
        "\\u0627\\u0644\\u0645\\u0630\\u0647\\u0628 \\u0641\\u064a "
        "\\u0647\\u0630\\u0647 \\u0627\\u0644\\u0645\\u0633\\u0623\\u0644\\u0629."
    )

    REACT_SYS = \"\"\"\\u0623\\u0646\\u062a \\u0639\\u0627\\u0644\\u0645 \\u0641\\u0642\\u0647\\u064a \\u0641\\u064a \\u0627\\u0644\\u0645\\u0630\\u0647\\u0628 {madhhab_ar}. \\u062a\\u0639\\u0645\\u0644 \\u0628\\u0646\\u0645\\u0637 ReAct.

\\u0642\\u0648\\u0627\\u0639\\u062f:
- \\u0643\\u0644 \\u0631\\u062f \\u064a\\u0628\\u062f\\u0623 \\u0628\\u0625\\u062d\\u062f\\u0649: Thought: \\u0623\\u0648 Action:
- Action: Retrieve[\\u0643\\u0644\\u0645\\u0627\\u062a \\u0628\\u062d\\u062b]  -> \\u0644\\u0644\\u0628\\u062d\\u062b
- Action: Finish[\\u0627\\u0644\\u062d\\u0643\\u0645: ... | \\u0627\\u0644\\u062f\\u0644\\u064a\\u0644: ... | \\u0627\\u0644\\u0627\\u0633\\u062a\\u062f\\u0644\\u0627\\u0644: ...]  -> \\u0644\\u0644\\u0625\\u062c\\u0627\\u0628\\u0629
- \\u0625\\u0630\\u0627 \\u0644\\u0645 \\u062a\\u062c\\u062f \\u062f\\u0644\\u064a\\u0644\\u0627\\u064b \\u0644\\u0645\\u0630\\u0647\\u0628\\u0643: Action: Finish[\\u0644\\u0627 \\u0631\\u0623\\u064a]
- \\u0644\\u0627 \\u062a\\u062e\\u062a\\u0631\\u0639 \\u0623\\u062f\\u0644\\u0629.\"\"\"

    def react_agent(question: str, madhhab: str, retrieval: dict,
                    max_steps: int = 4) -> dict:
        \"\"\"M2-A: ReAct for one madhhab. Uses pre-fetched retrieval context.\"\"\"
        madhhab_ar = MADHHAB_AR[madhhab]

        # If retrieval found nothing -> short-circuit
        if not retrieval['found']:
            return {'answer': NO_OPINION_MSG, 'trace': [], 'steps': 0,
                    'source': 'not_found'}

        # Prime with the retrieved context as first observation
        messages = [
            {'role': 'system', 'content': REACT_SYS.format(madhhab_ar=madhhab_ar)},
            {'role': 'user',   'content': f'\\u0627\\u0644\\u0645\\u0633\\u0623\\u0644\\u0629: {question}'},
            {'role': 'assistant', 'content': f'Thought: \\u0633\\u0623\\u0628\\u062d\\u062b \\u0641\\u064a \\u0645\\u0635\\u0627\\u062f\\u0631 {madhhab_ar}.\\nAction: Retrieve[{question[:40]}]'},
            {'role': 'user',   'content': f'Observation:\\n{retrieval[\"context_text\"][:600]}'},
        ]
        trace, final_answer = [], None

        for step in range(max_steps):
            response = llm_generate(messages, max_new_tokens=300, temp=0.2)
            trace.append(f'[Step {step+1}] {response.strip()}')
            messages.append({'role': 'assistant', 'content': response})

            if 'Action: Finish[' in response:
                try:
                    final_answer = response.split('Action: Finish[')[1].rstrip(']').strip()
                except IndexError:
                    final_answer = response
                break
            elif 'Action: Retrieve[' in response:
                try:
                    q = response.split('Action: Retrieve[')[1].split(']')[0]
                except IndexError:
                    q = question
                hits = retrieve_dense(q, top_k=2)
                # Filter hits to this madhhab's mentions
                mhits = [(i,s) for i,s in hits if chunk_mentions_madhhab(df.iloc[i]['text'], madhhab)]
                obs = get_context(mhits or hits[:1], n_chars=400)
                messages.append({'role': 'user', 'content': f'Observation:\\n{obs}'})

        return {'answer': final_answer or (trace[-1] if trace else NO_OPINION_MSG),
                'trace': trace, 'steps': len(trace),
                'source': retrieval['source']}

    print("[M2-A] ReAct agent defined.")
"""))

cells.append(code("""
    # ================================================================
    # M2-B: ChatCoT agent (single madhhab)
    # ================================================================
    def chatcot_agent(question: str, madhhab: str, retrieval: dict,
                      max_turns: int = 3) -> dict:
        \"\"\"M2-B: ChatCoT for one madhhab. Uses pre-fetched retrieval context.\"\"\"
        madhhab_ar = MADHHAB_AR[madhhab]

        if not retrieval['found']:
            return {'answer': NO_OPINION_MSG, 'turns': [], 'steps': 0,
                    'source': 'not_found'}

        # Few-shot exemplar baked into history (core ChatCoT contribution)
        messages = [
            {'role': 'system', 'content': (
                f'\\u0623\\u0646\\u062a \\u0639\\u0627\\u0644\\u0645 \\u0641\\u0642\\u0647\\u064a \\u0641\\u064a \\u0627\\u0644\\u0645\\u0630\\u0647\\u0628 {madhhab_ar}. '
                '\\u0644\\u0627 \\u062a\\u062c\\u0628 \\u0642\\u0628\\u0644 \\u0627\\u0644\\u0628\\u062d\\u062b. '
                '\\u0644\\u0644\\u0628\\u062d\\u062b: TOOL_CALL: Retriever | QUERY: [\\u0646\\u0635]. '
                '\\u0623\\u062e\\u0631\\u062c: [\\u0627\\u0644\\u062d\\u0643\\u0645] [\\u0627\\u0644\\u062f\\u0644\\u064a\\u0644] [\\u0627\\u0644\\u0627\\u0633\\u062a\\u062f\\u0644\\u0627\\u0644]. '
                '\\u0625\\u0630\\u0627 \\u0644\\u0645 \\u062a\\u062c\\u062f \\u0631\\u0623\\u064a \\u0644\\u0645\\u0630\\u0647\\u0628\\u0643 \\u0642\\u0644: \\u0644\\u0627 \\u0631\\u0623\\u064a.'
            )},
            {'role': 'user', 'content': (
                f'\\u0645\\u062b\\u0627\\u0644: \\u0633\\u064a\\u0627\\u0642 \\u0627\\u0644\\u0628\\u062d\\u062b:\\n{retrieval[\"context_text\"][:400]}\\n\\n'
                '\\u0647\\u0644 \\u0641\\u0647\\u0645\\u062a\\u061f'
            )},
            {'role': 'assistant', 'content':
             '\\u0646\\u0639\\u0645. \\u0633\\u0623\\u0628\\u062d\\u062b \\u0623\\u0648\\u0644\\u0627\\u064b \\u062b\\u0645 \\u0623\\u062c\\u064a\\u0628.'},
            {'role': 'user', 'content': f'\\u0627\\u0644\\u0645\\u0633\\u0623\\u0644\\u0629: {question}\\n\\u0641\\u0643\\u0631 \\u062e\\u0637\\u0648\\u0629 \\u0628\\u062e\\u0637\\u0648\\u0629.'},
        ]

        turns, final_answer = [], None
        for turn in range(max_turns):
            response = llm_generate(messages, max_new_tokens=350, temp=0.3)
            turns.append(response.strip())
            messages.append({'role': 'assistant', 'content': response})

            if 'TOOL_CALL: Retriever' in response:
                try: q = response.split('QUERY:')[1].split('\\n')[0].strip()
                except: q = question
                hits = retrieve_dense(q, top_k=3)
                mhits = [(i,s) for i,s in hits if chunk_mentions_madhhab(df.iloc[i]['text'], madhhab)]
                obs = get_context(mhits or hits[:1], n_chars=400)
                messages.append({'role': 'user', 'content': f'Tool Result:\\n{obs}\\n\\u0623\\u0643\\u0645\\u0644 \\u062a\\u0641\\u0643\\u064a\\u0631\\u0643.'})
            else:
                final_answer = response
                break

        return {'answer': final_answer or (turns[-1] if turns else NO_OPINION_MSG),
                'turns': turns, 'steps': len(turns),
                'source': retrieval['source']}

    print("[M2-B] ChatCoT agent defined.")
"""))

cells.append(code("""
    # ================================================================
    # Run all 4 madhhab agents and display side-by-side
    # ================================================================
    MADHAHIB = ['hanafi', 'maliki', 'shafii', 'hanbali']

    def run_four_agents(question: str, method: str = 'react') -> dict:
        \"\"\"Run all 4 madhhab agents on a question using specified method.

        Args:
            question: Arabic fiqh question
            method:   'react' (M2-A) or 'chatcot' (M2-B)
        Returns:
            dict madhhab -> {answer, steps, source}
        \"\"\"
        results = {}
        print(f"\\n{'='*65}")
        print(f"QUESTION: {question}")
        print(f"METHOD  : {method.upper()}")
        print('='*65)

        for madhhab in MADHAHIB:
            print(f"\\n[{MADHHAB_AR[madhhab]}] retrieving...")
            retrieval = retrieve_for_madhhab(question, madhhab, llm_fn=llm_generate)
            print(f"  source={retrieval['source']}, found={retrieval['found']}")

            t0 = time.time()
            if method == 'react':
                out = react_agent(question, madhhab, retrieval)
            else:
                out = chatcot_agent(question, madhhab, retrieval)
            out['time'] = time.time() - t0

            results[madhhab] = out
            print(f"  [{MADHHAB_AR[madhhab]}] ({out['time']:.0f}s, steps={out['steps']}):")
            print(f"  {out['answer'][:250]}")

        return results

    # Test on one question
    TEST_Q = EVAL_SET[0]['question_ar']
    react_results = run_four_agents(TEST_Q, method='react')

    print("\\n\\n--- Running ChatCoT on same question ---")
    cot_results   = run_four_agents(TEST_Q, method='chatcot')
"""))

# ---------------------------------------------------------------------------
# MODULE 3 — DEBATE & SYNTHESIS
# ---------------------------------------------------------------------------
cells.append(md("""
    ---
    ## Module 3 — Debate & Synthesis

    After all four agents produce their rulings, the coordination layer
    compares them and extracts scholarly meaning from their agreements and
    disagreements.

    ### M3-A: MetaGPT SOP Moderator
    > **Paper:** Hong et al. (2023). *MetaGPT: Meta Programming for A Multi-Agent
    > Collaborative Framework.* ICLR 2024.
    > A Moderator role receives all four rulings and applies a structured SOP:
    > summarise, compare, conclude.

    ### M3-B: Communicative Council + Ikhtilaf Detection
    > **Paper:** Qian et al. (2023). *Communicative Agents for Software Development.*
    > ACL 2024.
    > Agents communicate: each sees the others' rulings and may revise.
    > A Facilitator then extracts *ikhtilaf_root* (the usuli reason for disagreement).
"""))

cells.append(code("""
    # ================================================================
    # M3-A: MetaGPT SOP Moderator
    # ================================================================
    def metagpt_moderator(question: str, agent_results: dict) -> str:
        \"\"\"M3-A: MetaGPT SOP — Moderator synthesises 4 rulings via SOP.

        SOP steps:
          1. Summarise each madhhab's ruling.
          2. Identify consensus / partial-agreement / disagreement.
          3. Produce a structured comparative table.
        \"\"\"
        rulings_text = ''
        for mdb in MADHAHIB:
            r = agent_results.get(mdb, {})
            ar_name = MADHHAB_AR[mdb]
            ans = r.get('answer', NO_OPINION_MSG)
            rulings_text += f'\\n\\n** {ar_name} ** (source={r.get(\"source\",\"?\")}):  {ans[:300]}'

        system = (
            '\\u0623\\u0646\\u062a \\u0631\\u0626\\u064a\\u0633 \\u0645\\u062c\\u0644\\u0633 \\u0627\\u0644\\u0641\\u0642\\u0647 \\u0627\\u0644\\u0645\\u0642\\u0627\\u0631\\u0646. '
            '\\u0644\\u062f\\u064a\\u0643 \\u0641\\u062a\\u0627\\u0648\\u0649 \\u0627\\u0644\\u0645\\u0630\\u0627\\u0647\\u0628 \\u0627\\u0644\\u0623\\u0631\\u0628\\u0639\\u0629. \\u0623\\u062e\\u0631\\u062c:\\n'
            '1. \\u062c\\u062f\\u0648\\u0644 \\u0645\\u0642\\u0627\\u0631\\u0646\\u0629: \\u0627\\u0644\\u0645\\u0630\\u0647\\u0628 | \\u0627\\u0644\\u062d\\u0643\\u0645 | \\u0627\\u0644\\u062f\\u0644\\u064a\\u0644\\n'
            '2. \\u0646\\u0642\\u0627\\u0637 \\u0627\\u0644\\u0627\\u062a\\u0641\\u0627\\u0642\\n'
            '3. \\u0646\\u0642\\u0627\\u0637 \\u0627\\u0644\\u0627\\u062e\\u062a\\u0644\\u0627\\u0641\\n'
            '4. \\u0627\\u0644\\u062d\\u0643\\u0645 \\u0639\\u0646\\u062f \\u0627\\u0644\\u062c\\u0645\\u0647\\u0648\\u0631 (\\u0625\\u0646 \\u0648\\u062c\\u062f)'
        )
        user = f'\\u0627\\u0644\\u0645\\u0633\\u0623\\u0644\\u0629: {question}\\n\\u0641\\u062a\\u0627\\u0648\\u0649 \\u0627\\u0644\\u0645\\u0630\\u0627\\u0647\\u0628:{rulings_text}'
        return run_role(system, user, max_tokens=700)

    print("[M3-A] MetaGPT moderator defined.")
"""))

cells.append(code("""
    # ================================================================
    # M3-B: Communicative Council + Ikhtilaf Root Detection
    # ================================================================
    def communicative_council(question: str, agent_results: dict) -> dict:
        \"\"\"M3-B: Communicative council — agents see each other, then facilitator
        extracts ikhtilaf_root (the usuli reason for disagreement).\"\"\"

        # Phase A: Each agent optionally revises after seeing others
        revised = {}
        for mdb in MADHAHIB:
            ar = MADHHAB_AR[mdb]
            my_answer = agent_results.get(mdb, {}).get('answer', NO_OPINION_MSG)

            # Build "others" summary
            others = ''
            for other_mdb in MADHAHIB:
                if other_mdb == mdb: continue
                other_ans = agent_results.get(other_mdb, {}).get('answer', NO_OPINION_MSG)
                others += f'{MADHHAB_AR[other_mdb]}: {other_ans[:150]}\\n'

            system = (
                f'\\u0623\\u0646\\u062a \\u0641\\u0642\\u064a\\u0647 {ar}. \\u0631\\u0623\\u064a\\u062a \\u0622\\u0631\\u0627\\u0621 \\u0627\\u0644\\u0645\\u0630\\u0627\\u0647\\u0628 \\u0627\\u0644\\u0623\\u062e\\u0631\\u0649. '
                '\\u0647\\u0644 \\u062a\\u0631\\u064a\\u062f \\u062a\\u0639\\u062f\\u064a\\u0644 \\u0631\\u0623\\u064a\\u0643\\u061f \\u0625\\u0630\\u0627 \\u0644\\u0627\\u060c \\u0643\\u0631\\u0631\\u0647 \\u0643\\u0645\\u0627 \\u0647\\u0648.'
            )
            user = (
                f'\\u0631\\u0623\\u064a\\u0643 \\u0627\\u0644\\u0623\\u0648\\u0644: {my_answer[:200]}\\n\\n'
                f'\\u0622\\u0631\\u0627\\u0621 \\u0627\\u0644\\u0645\\u0630\\u0627\\u0647\\u0628 \\u0627\\u0644\\u0623\\u062e\\u0631\\u0649:\\n{others}'
                '\\u0631\\u0623\\u064a\\u0643 \\u0627\\u0644\\u0646\\u0647\\u0627\\u0626\\u064a:'
            )
            revised[mdb] = run_role(system, user, max_tokens=300)
            gc.collect(); torch.cuda.empty_cache()

        # Phase B: Facilitator — consensus + ikhtilaf_root
        all_revised = ''
        for mdb in MADHAHIB:
            all_revised += f'\\n{MADHHAB_AR[mdb]}: {revised[mdb][:200]}'

        facilitator_sys = (
            '\\u0623\\u0646\\u062a \\u0631\\u0626\\u064a\\u0633 \\u0645\\u062c\\u0644\\u0633 \\u0627\\u0644\\u0641\\u0642\\u0647 \\u0627\\u0644\\u0645\\u0642\\u0627\\u0631\\u0646. \\u0623\\u062e\\u0631\\u062c:\\n'
            '1. \\u0646\\u0642\\u0627\\u0637 \\u0627\\u0644\\u0627\\u062a\\u0641\\u0627\\u0642\\n'
            '2. \\u0646\\u0642\\u0627\\u0637 \\u0627\\u0644\\u0627\\u062e\\u062a\\u0644\\u0627\\u0641\\n'
            '3. \\u0633\\u0628\\u0628 \\u0627\\u0644\\u0627\\u062e\\u062a\\u0644\\u0627\\u0641 \\u0627\\u0644\\u0623\\u0635\\u0648\\u0644\\u064a (ikhtilaf_root)\\n'
            '4. \\u062a\\u0635\\u0646\\u064a\\u0641: \\u0627\\u062a\\u0641\\u0627\\u0642 / \\u0627\\u062a\\u0641\\u0627\\u0642 \\u062c\\u0632\\u0626\\u064a / \\u0627\\u062e\\u062a\\u0644\\u0627\\u0641'
        )
        consensus = run_role(
            facilitator_sys,
            f'\\u0627\\u0644\\u0645\\u0633\\u0623\\u0644\\u0629: {question}\\n\\u0627\\u0644\\u0622\\u0631\\u0627\\u0621 \\u0627\\u0644\\u0646\\u0647\\u0627\\u0626\\u064a\\u0629:{all_revised}',
            max_tokens=600,
        )
        return {'revised_rulings': revised, 'consensus': consensus}

    print("[M3-B] Communicative council defined.")
"""))

cells.append(code("""
    # -- Run Module 3 on test question ---
    print("Running M3-A MetaGPT Moderator...")
    t0 = time.time()
    meta_synthesis = metagpt_moderator(TEST_Q, react_results)
    meta_time = time.time() - t0
    print(f"Done ({meta_time:.0f}s):\\n{meta_synthesis[:600]}")

    print("\\nRunning M3-B Communicative Council...")
    t0 = time.time()
    council_out = communicative_council(TEST_Q, react_results)
    council_time = time.time() - t0
    print(f"Done ({council_time:.0f}s):\\n{council_out['consensus'][:600]}")
"""))

# ---------------------------------------------------------------------------
# MODULE 4 — EVALUATION
# ---------------------------------------------------------------------------
cells.append(md("""
    ---
    ## Module 4 — Evaluation

    ### M4-A: Automated Metrics
    - **Structural completeness**: does output contain الحكم / الدليل / الاستدلال?
    - **BERTScore F1**: semantic similarity to FiqhQA gold answer per madhhab.
    - **No-opinion rate**: fraction of questions where agent correctly admits no position.

    ### M4-B: LLM-as-Judge
    > **Paper:** Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench.* NeurIPS 2023.
    > Rubric: completeness (0-3) + grounding (0-3) + accuracy (0-3) = 9 max.
"""))

cells.append(code("""
    from bert_score import score as bert_score_fn

    REQUIRED_FIELDS = ['\\u0627\\u0644\\u062d\\u0643\\u0645',
                       '\\u0627\\u0644\\u062f\\u0644\\u064a\\u0644',
                       '\\u0627\\u0644\\u0627\\u0633\\u062a\\u062f\\u0644\\u0627\\u0644']

    def structural_score(text: str) -> float:
        return sum(1 for f in REQUIRED_FIELDS if f in (text or '')) / len(REQUIRED_FIELDS)

    def is_no_opinion(text: str) -> bool:
        return '\\u0644\\u0627 \\u0631\\u0623\\u064a' in (text or '')

    JUDGE_SYS = (
        '\\u0623\\u0646\\u062a \\u0645\\u062d\\u0643\\u0651\\u0645 \\u0641\\u0642\\u0647\\u064a. \\u0642\\u064a\\u0651\\u0645 \\u0639\\u0644\\u0649 0-3 \\u0644\\u0643\\u0644 \\u0645\\u0639\\u064a\\u0627\\u0631:\\n'
        '1. \\u0627\\u0644\\u0627\\u0643\\u062a\\u0645\\u0627\\u0644: [\\u0627\\u0644\\u062d\\u0643\\u0645] [\\u0627\\u0644\\u062f\\u0644\\u064a\\u0644] [\\u0627\\u0644\\u0627\\u0633\\u062a\\u062f\\u0644\\u0627\\u0644]\\n'
        '2. \\u0627\\u0644\\u0627\\u0633\\u062a\\u0646\\u0627\\u062f: \\u0627\\u0644\\u062f\\u0644\\u064a\\u0644 \\u0645\\u0646 \\u0627\\u0644\\u0633\\u064a\\u0627\\u0642 \\u0644\\u0627 \\u0645\\u0646 \\u0627\\u0644\\u0630\\u0627\\u0643\\u0631\\u0629\\n'
        '3. \\u0627\\u0644\\u062f\\u0642\\u0629: \\u0627\\u0644\\u062d\\u0643\\u0645 \\u0635\\u062d\\u064a\\u062d \\u0644\\u0644\\u0645\\u0630\\u0647\\u0628\\n'
        '\\u0627\\u0644\\u0634\\u0643\\u0644: \\u0627\\u0644\\u0627\\u0643\\u062a\\u0645\\u0627\\u0644: X\\n\\u0627\\u0644\\u0627\\u0633\\u062a\\u0646\\u0627\\u062f: X\\n\\u0627\\u0644\\u062f\\u0642\\u0629: X\\n\\u0627\\u0644\\u0645\\u062c\\u0645\\u0648\\u0639: X/9'
    )

    def llm_judge(question: str, output: str, context: str) -> dict:
        if is_no_opinion(output):
            return {'completeness': 0, 'grounding': 0, 'accuracy': 0, 'total': 0,
                    'note': 'no_opinion'}
        user = (f'\\u0627\\u0644\\u0633\\u0624\\u0627\\u0644: {question}\\n'
                f'\\u0627\\u0644\\u0633\\u064a\\u0627\\u0642:\\n{context[:400]}\\n'
                f'\\u0627\\u0644\\u0641\\u062a\\u0648\\u0649:\\n{output[:500]}')
        score_text = run_role(JUDGE_SYS, user, max_tokens=80)
        s = {'completeness': 0, 'grounding': 0, 'accuracy': 0, 'total': 0, 'raw': score_text}
        map_ = {'\\u0627\\u0644\\u0627\\u0643\\u062a\\u0645\\u0627\\u0644': 'completeness',
                '\\u0627\\u0644\\u0627\\u0633\\u062a\\u0646\\u0627\\u062f': 'grounding',
                '\\u0627\\u0644\\u062f\\u0642\\u0629': 'accuracy'}
        for line in score_text.splitlines():
            for ar, en in map_.items():
                if ar in line:
                    m = re.search(r'(\\d)', line)
                    if m: s[en] = min(int(m.group(1)), 3)
        s['total'] = s['completeness'] + s['grounding'] + s['accuracy']
        return s

    print("M4 metrics defined.")
"""))

cells.append(code("""
    # ================================================================
    # Full evaluation on FiqhQA sample
    # ================================================================
    random.seed(42)
    SAMPLE = random.sample(EVAL_SET, min(10, len(EVAL_SET)))
    METHODS = ['react', 'chatcot']

    all_eval = []  # one dict per question per madhhab per method

    for q_idx, item in enumerate(SAMPLE):
        q = item['question_ar']
        print(f"\\n[{q_idx+1}/{len(SAMPLE)}] {q[:70]}")
        print(f"  Agreement: {item.get('Agreement','?')}")

        row = {'question': q, 'agreement': item.get('Agreement', '')}

        for method in METHODS:
            m_results = run_four_agents(q, method=method)
            for mdb in MADHAHIB:
                gold = item.get(FIQHQA_COLS[mdb], '')
                ans  = m_results[mdb].get('answer', '')
                row[f'{method}_{mdb}_answer'] = ans
                row[f'{method}_{mdb}_gold']   = gold
                row[f'{method}_{mdb}_struct']  = structural_score(ans)
                row[f'{method}_{mdb}_no_op']   = is_no_opinion(ans)
                row[f'{method}_{mdb}_time']    = m_results[mdb].get('time', 0)

        all_eval.append(row)

    print("\\nAll evaluation questions complete.")
"""))

cells.append(code("""
    # ================================================================
    # Compute BERTScore + LLM-as-Judge + print results table
    # ================================================================
    print("Computing BERTScore vs FiqhQA gold answers...")

    bert_results = {}
    for method in METHODS:
        for mdb in MADHAHIB:
            preds = [r[f'{method}_{mdb}_answer'] for r in all_eval]
            refs  = [r[f'{method}_{mdb}_gold']   for r in all_eval]
            if any(p.strip() for p in preds):
                _, _, F1 = bert_score_fn(preds, refs, lang='ar', verbose=False)
                bert_results[f'{method}_{mdb}'] = round(F1.mean().item(), 3)
            else:
                bert_results[f'{method}_{mdb}'] = 0.0

    print("Running LLM-as-Judge (first 3 questions)...")
    judge_results = {}
    for method in METHODS:
        for mdb in MADHAHIB:
            scores = []
            for row in all_eval[:3]:
                q   = row['question']
                ans = row[f'{method}_{mdb}_answer']
                hits = retrieve_dense(q, top_k=1)
                ctx  = get_context(hits)
                j = llm_judge(q, ans, ctx)
                scores.append(j['total'])
            judge_results[f'{method}_{mdb}'] = round(sum(scores)/max(len(scores),1), 2)

    # Print table
    print("\\n" + "="*80)
    print(f"COMPARATIVE EVALUATION — FiqhQA Benchmark ({len(all_eval)} questions)")
    print("="*80)
    hdr = f"{'Method + Madhhab':<22} {'Struct':>7} {'BERT-F1':>8} {'Judge/9':>8} {'NoOp%':>7} {'Time':>7}"
    print(hdr)
    print("-"*80)
    for method in METHODS:
        for mdb in MADHAHIB:
            key     = f'{method}_{mdb}'
            struct  = sum(r[f'{key}_struct'] for r in all_eval) / len(all_eval)
            no_op   = sum(r[f'{key}_no_op'] for r in all_eval) / len(all_eval) * 100
            avg_t   = sum(r[f'{key}_time']   for r in all_eval) / len(all_eval)
            label   = f"{method.upper()} | {MADHHAB_AR[mdb]}"
            print(f"{label:<22} {struct:>7.3f} {bert_results[key]:>8.3f} "
                  f"{judge_results[key]:>8.2f} {no_op:>6.0f}% {avg_t:>6.0f}s")
        print("-"*80)
    print()
    print("Struct  : fraction of [alHukm/alDalil/alIstidlal] in output")
    print("BERT-F1 : semantic similarity to FiqhQA gold (per-madhhab)")
    print("Judge/9 : LLM-as-Judge completeness + grounding + accuracy")
    print("NoOp%   : fraction of questions where agent said 'no opinion'")

    # Agreement breakdown
    print("\\n--- Performance by Agreement Type (BERT-F1) ---")
    for agree in ['Yes', 'No']:
        sub = [r for r in all_eval if r.get('agreement','') == agree]
        if not sub: continue
        label = 'Consensus' if agree == 'Yes' else 'Disputed'
        for method in METHODS:
            for mdb in MADHAHIB:
                preds = [r[f'{method}_{mdb}_answer'] for r in sub]
                refs  = [r[f'{method}_{mdb}_gold']   for r in sub]
                if any(p.strip() for p in preds):
                    _, _, F1 = bert_score_fn(preds, refs, lang='ar', verbose=False)
                    v = round(F1.mean().item(), 3)
                else:
                    v = 0.0
                print(f"  {label} | {method} | {MADHHAB_AR[mdb]}: BERT-F1={v}")
"""))

cells.append(md("""
    ---
    ## Discussion

    | Method | Architecture | Strengths | Weaknesses |
    |--------|-------------|-----------|------------|
    | **M2-A ReAct × 4** | 4 parallel ReAct agents | Transparent trace; each agent auditable | More LLM calls; slower |
    | **M2-B ChatCoT × 4** | 4 parallel ChatCoT agents | Few-shot priming → stable tool-use | Less explicit reasoning trace |
    | **M3-A MetaGPT** | SOP Moderator post-agents | Structured comparative table | No inter-agent revision |
    | **M3-B Council** | Communicative revision + Facilitator | Extracts ikhtilaf_root; agents may revise | Most expensive |

    **Key design choices:**
    - **Finetune-first retrieval** ensures each agent draws from its school's verified positions before falling back to raw book text.
    - **"No opinion" signal** prevents fabrication — agents explicitly admit when their school has no recorded position on a masala.
    - **FiqhQA per-madhhab gold** enables per-school BERT-F1 comparison, not just overall accuracy.
    - **Ikhtilaf_root** (M3-B) surfaces the usuli reason for disagreement — a unique output that no single-agent system can produce.
"""))

# ---------------------------------------------------------------------------
# Write notebook
# ---------------------------------------------------------------------------
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

with open('phase1_comparative.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"Written phase1_comparative.ipynb  ({len(cells)} cells)")
