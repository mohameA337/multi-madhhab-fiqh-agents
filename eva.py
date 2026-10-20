import json
import re
from pathlib import Path

# ── paths ────────────────────────────────────────────────────────
BASE = Path('data/finetune')   # adjust if needed
FILES = {
    'hanafi':  BASE / 'train_hanafi.jsonl',
    'maliki':  BASE / 'train_maliki.jsonl',
    'shafii':  BASE / 'train_shafii.jsonl',
    'hanbali': BASE / 'train_hanbali.jsonl',
}

def normalize(text):
    text = re.sub('[إأآا]', 'ا', text or '')
    text = re.sub(r'[\s؟?،,\.]+', ' ', text)
    return text.strip().lower()

# ── load all 4 files ─────────────────────────────────────────────
data = {}
for mdb, path in FILES.items():
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            rows.append(json.loads(line))
    data[mdb] = {normalize(r['instruction']): r for r in rows}
    print(f"{mdb:<8}: {len(rows)} records")

# ── find questions common to ALL 4 files ─────────────────────────
sets = [set(data[mdb].keys()) for mdb in FILES]
common = sets[0] & sets[1] & sets[2] & sets[3]
print(f"\nQuestions found in all 4 finetune files: {len(common)}")

# ── pick 10 examples ─────────────────────────────────────────────
import random
random.seed(42)
sample_keys = random.sample(sorted(common), min(10, len(common)))

examples = []
for key in sample_keys:
    entry = {'question': data['hanafi'][key]['instruction']}
    for mdb in FILES:
        row = data[mdb][key]
        out = row['output']
        if isinstance(out, str):
            try: out = json.loads(out)
            except: out = {}
        entry[mdb] = {
            'hukm':     out.get('hukm', ''),
            'dalil':    out.get('dalil', []),
            'istidlal': out.get('istidlal', ''),
        }
    examples.append(entry)

# ── print ────────────────────────────────────────────────────────
for i, ex in enumerate(examples, 1):
    print(f"\n{'='*60}")
    print(f"[{i}] {ex['question']}")
    for mdb in FILES:
        print(f"  {mdb:<8}: {ex[mdb]['hukm'][:80]}")

# ── save ─────────────────────────────────────────────────────────
out_path = Path('data/eval_common_10.jsonl')
with open(out_path, 'w', encoding='utf-8') as f:
    for ex in examples:
        f.write(json.dumps(ex, ensure_ascii=False) + '\n')

print(f"\nSaved {len(examples)} examples → {out_path}")
