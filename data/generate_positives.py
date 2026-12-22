#!/usr/bin/env python3
"""Step 5: write k factually consistent ("positive") summaries per dialogue with an open teacher LLM.

Generate (resumable; already-finished dialogues are skipped):
    python data/generate_positives.py --source data/processed/train_subset.jsonl \
        --out data/processed/positives.jsonl

Check coverage (the Step 5 "done when" test; exits with 1 if anything is missing):
    python data/generate_positives.py --source data/processed/train_subset.jsonl \
        --out data/processed/positives.jsonl --check
"""

import argparse
import json
import os
import sys

# The prompt from the paper (Zhu, Lau and Qi, 2025, Section 3.1 and Figure 2).
PROMPT = "Summarize the following dialogue in less than 4 sentences: {dialog}"
DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"  # open weights, Apache-2.0


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalise(text):
    # Some SAMSum copies use Windows line endings; the prompt should not depend on them.
    return text.replace("\r\n", "\n").strip()


def load_done(path):
    done = {}
    if os.path.exists(path):
        for r in read_jsonl(path):
            done[str(r["id"])] = r
    return done


def generate(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    rows = read_jsonl(args.source)
    done = load_done(args.out)
    todo = [r for r in rows if str(r["id"]) not in done]
    print(f"{len(rows)} dialogues in source, {len(done)} already done, {len(todo)} to do")
    if not todo:
        return
    if not torch.cuda.is_available():
        sys.exit("No GPU found. In Colab: Runtime > Change runtime type > T4 GPU, then rerun.")

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    quant = {}
    if args.load_4bit:  # lets a 7B model fit on a T4; needs bitsandbytes
        from transformers import BitsAndBytesConfig
        quant["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, **quant,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map={"": 0},  # whole model on the GPU: fail loudly instead of offloading
    ).eval()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    meta = {
        "model": args.model, "load_4bit": args.load_4bit, "prompt": PROMPT, "k": args.k, "seed": args.seed,
        "temperature": args.temperature, "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens, "transformers": transformers.__version__,
        "torch": torch.__version__, "device": torch.cuda.get_device_name(0)
        if torch.cuda.is_available() else "cpu",
    }
    with open(args.out + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    with open(args.out, "a", encoding="utf-8") as out:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start:start + args.batch_size]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": PROMPT.format(dialog=normalise(r["text"]))}],
                    tokenize=False, add_generation_prompt=True,
                )
                for r in batch
            ]
            enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc, do_sample=True, temperature=args.temperature, top_p=args.top_p,
                    num_return_sequences=args.k, max_new_tokens=args.max_new_tokens,
                    pad_token_id=tok.pad_token_id,
                )
            # Outputs come back grouped by prompt: k consecutive sequences per dialogue.
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, r in enumerate(batch):
                outs = [t.strip() for t in texts[i * args.k:(i + 1) * args.k]]
                record = {
                    "id": str(r["id"]),
                    "dialogue": normalise(r["text"]),
                    "positives": [t for t in outs if t],
                    "n_returned": len(outs),
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{start + len(batch)}/{len(todo)} done")


def check(args):
    rows = read_jsonl(args.source)
    done = load_done(args.out)
    source_ids = {str(r["id"]) for r in rows}
    missing = sorted(source_ids - set(done))
    short = sorted(i for i in source_ids & set(done) if len(done[i]["positives"]) < args.k)
    duplicates = sorted(
        i for i in source_ids & set(done)
        if len({p.lower() for p in done[i]["positives"]}) < len(done[i]["positives"])
    )
    extra = sorted(set(done) - source_ids)

    print(f"source dialogues:        {len(source_ids)}")
    print(f"with {args.k} positives:        {len(source_ids & set(done)) - len(short)}")
    print(f"missing:                 {len(missing)}")
    print(f"fewer than {args.k} non-empty:  {len(short)}")
    print(f"containing repeats:      {len(duplicates)}")
    print(f"not in source (stale):   {len(extra)}")
    for name, ids in [("missing", missing), ("short", short), ("repeats", duplicates)]:
        if ids:
            print(f"  {name} e.g.: {ids[:5]}")
    ok = not missing and not short
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", required=True, help="JSONL with id and text (Step 3 output)")
    p.add_argument("--out", required=True, help="positives JSONL (resumable)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--load-4bit", action="store_true", help="4-bit weights")
    p.add_argument("--k", type=int, default=3, help="positives per dialogue")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=4, help="dialogues per batch")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--check", action="store_true", help="only check coverage, do not generate")
    args = p.parse_args(argv)
    if args.check:
        sys.exit(check(args))
    generate(args)


if __name__ == "__main__":
    main()
