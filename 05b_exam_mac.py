# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "torch==2.16.0", "transformers==5.27.1", "peft==0.22.0", "bitsandbytes==0.51.0", "accelerate==1.16.0",
#   "pandas", "pyarrow", "scikit-learn", "tqdm", "python-dotenv",
# ]
# ///
"""
The exam for fine-tuned Llama, on a Mac (the same test as Cell 18 of notebook 05).

Run it from the project folder:   uv run 05b_exam_mac.py

uv installs the libraries in a separate place, so your other Python environments don't change.
The trained weights in MODELS are private: put your own there.
Every batch is saved. If the Mac sleeps or you press Ctrl+C, run the same command and it continues where it stopped.
"""
import json
import os
import subprocess
import sys
from getpass import getpass
from pathlib import Path

import pandas as pd
import torch
from dotenv import load_dotenv
from huggingface_hub import HfApi
from peft import PeftModel
from sklearn.metrics import f1_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HERE = Path(__file__).resolve().parent
PROGRESS = HERE / "data" / "exam_mac_progress.json"
ANSWERS = HERE / "results" / "part5_test_answers.json"

BASE_MODEL = "meta-llama/Llama-3.2-3B"
HUB_FULL = "raghu619/Llama-3.2-3B-shopify-shelves"
MODELS = {"Llama, 20,027 products": (HUB_FULL, 75.4),      # name: (weights, score on 500 validation products after training)
          "Llama, 2,000 products": (HUB_FULL + "-2k", 64.0)}


for folder in (PROGRESS.parent, ANSWERS.parent):
    folder.mkdir(exist_ok=True)


# ---------- 1. Is this Mac ready? ----------
if not torch.backends.mps.is_available():
    sys.exit("STOP: this Mac's GPU isn't available to PyTorch.")
RAM_GB = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
ROOMY = RAM_GB >= 15
print(f"Mac GPU found | {RAM_GB:.0f} GB of memory")
if sys.platform == "darwin":
    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])      # no sleep while this runs (a closed lid still sleeps)


# ---------- 2. Hugging Face: can we open all three models? ----------
def can_open(token) -> bool:
    try:
        for repo in (BASE_MODEL, *(hub for hub, _ in MODELS.values())):
            HfApi(token=token).auth_check(repo)
        return True
    except Exception as e:
        print(f"This token can't open one of the models ({type(e).__name__}).")
        return False

load_dotenv(Path.home() / "projects/llm_engineering/.env")      # your key file, if you have one
token = os.getenv("HF_TOKEN")
while not (token and can_open(token)):
    token = getpass("Paste your Hugging Face token (it stays hidden), then press Enter: ").strip()
os.environ["HF_TOKEN"] = token
print("Hugging Face: all three models are open to you")


# ---------- 3. The products ----------
train, val, test = (pd.read_parquet(HERE / "data_hf" / f"{s}.parquet") for s in ("train", "validation", "test"))
CATEGORIES = sorted(train["label"].unique())
assert (len(train), len(val), len(test), len(CATEGORIES)) == (20027, 2498, 2497, 141)
dev = val.sample(100, random_state=42)                               # the 100 products from Part 4
check = val.drop(dev.index).sample(500, random_state=42)             # the 500 used to score each model after training


# ---------- 4. Llama, rounded to 4 bits exactly as in training ----------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = "<|finetune_right_pad_id|>"
tokenizer.padding_side = "left"
tokenizer.clean_up_tokenization_spaces = False
EOS = tokenizer.eos_token_id

print("Loading Llama. The first time, this downloads about 6.5 GB.")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16),
    dtype=torch.float16, device_map={"": "cpu" if ROOMY else "mps"})
if ROOMY:
    # The T4 unpacks the rounded weights every time it uses them. With enough memory we unpack once: same numbers, less work.
    model = model.dequantize(dtype=torch.float16)
    model = model.to("mps")
model.eval()
model.generation_config.do_sample = False
model.generation_config.temperature = None
model.generation_config.top_p = None
model.generation_config.pad_token_id = tokenizer.pad_token_id


# ---------- 5. Asking Llama for one of our 141 categories (the same functions as notebook 05) ----------
def make_prompt(summary: str) -> str:
    ids = tokenizer(summary, add_special_tokens=False).input_ids
    if len(ids) > 128:
        summary = tokenizer.decode(ids[:128]).rstrip()
    return f"Which category does this product belong to?\n\n{summary}\n\nCategory:"

TREE = {}
for name in CATEGORIES:
    node = TREE
    for t in tokenizer(f" {name}", add_special_tokens=False).input_ids + [EOS]:
        node = node.setdefault(t, {})

def allowed_next(written):
    node = TREE
    for t in written:
        if t == EOS:
            return [EOS]
        node = node[t]
    return list(node)

saved = json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {}

def save(path: Path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data))
    temp.replace(path)               # swap in one step, so a crash can't leave half a file

def right_share(answers, labels) -> float:
    return 100 * sum(a == l for a, l in zip(answers, labels)) / len(labels)

def classify(tuned, frame, key, title, stop_below=None):
    """One category per product. Longest products first: if memory is a problem, we find out in the first batch."""
    done = saved.setdefault(key, {})
    prompts = [make_prompt(s) for s in frame["summary"]]
    labels = frame["label"].tolist()
    order = sorted(range(len(prompts)), key=lambda i: -len(tokenizer(prompts[i]).input_ids))
    left = [i for i in order if str(i) not in done]
    size = 32 if ROOMY else 8
    with tqdm(total=len(prompts), initial=len(prompts) - len(left), desc=title, unit="product") as bar:
        for b in range(0, len(left), size):
            rows = left[b:b + size]
            batch = tokenizer([prompts[i] for i in rows], return_tensors="pt", padding=True).to(tuned.device)
            start = batch["input_ids"].shape[1]
            with torch.inference_mode():
                out = tuned.generate(**batch, max_new_tokens=16,
                                     prefix_allowed_tokens_fn=lambda _, ids: allowed_next(ids[start:].tolist()))
            for i, text in zip(rows, tokenizer.batch_decode(out[:, start:], skip_special_tokens=True)):
                assert text.strip() in CATEGORIES, f"Not one of our categories: {text!r}"
                done[str(i)] = text.strip()
            save(PROGRESS, saved)
            bar.update(len(rows))
            if stop_below and len(done) >= 96:
                so_far = right_share(list(done.values()), [labels[int(i)] for i in done])
                if so_far < stop_below:
                    sys.exit(f"\nSTOP: only {so_far:.0f}% right so far, so something is wrong on this Mac. The exam wasn't touched.")
    return [done[str(i)] for i in range(len(prompts))]


# ---------- 6. The exam ----------
truth = test["label"].tolist()
exam = {"test_labels": truth, "check_labels": check["label"].tolist(), "test": {}, "check": {}, "run_on": "Mac (MPS), NF4 weights, float16"}
for name, (hub, known) in MODELS.items():
    tuned = PeftModel.from_pretrained(model, hub)
    tuned.eval()
    exam["check"][name] = classify(tuned, check, f"check | {name}", f"{name}: right weights?", stop_below=known - 20)
    again = right_share(exam["check"][name], exam["check_labels"])
    print(f"{name}: {again:.1f}% on the 500 validation products, {known:.1f}% when it was trained")
    if abs(again - known) >= 1.5:
        sys.exit("STOP: this isn't the score it had after training. The exam wasn't touched for this model.")
    exam["test"][name] = classify(tuned, test, f"test | {name}", f"{name}: THE EXAM")
    save(ANSWERS, exam)
    print(f"{name}: {right_share(exam['test'][name], truth):.1f}% of 2,497 test products in the right category\n")
    try:
        HfApi(token=token).upload_file(path_or_fileobj=str(ANSWERS), path_in_repo="exam_answers.json", repo_id=HUB_FULL)
    except Exception as e:
        print(f"(Not copied to Hugging Face: {type(e).__name__}. The answers are safe in results/.)")
    model = tuned.unload()


# ---------- 7. The scoreboard ----------
aisle = lambda names: [n.split(" > ")[0] for n in names]
print("THE EXAM: 2,497 test products")
print("  Untrained Llama 22.1% | logistic regression (Part 3) 49.8% | wide layer (Part 4) 53.5%")
for name, answers in exam["test"].items():
    print(f"  {name:24} right category {right_share(answers, truth):.1f}% | right aisle {right_share(aisle(answers), aisle(truth)):.1f}% "
          f"| macro-F1 {f1_score(truth, answers, average='macro', zero_division=0):.3f} | uses {len(set(answers))} of 141 categories")
print("DONE. The answers are in results/part5_test_answers.json")
