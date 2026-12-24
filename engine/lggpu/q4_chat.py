#!/usr/bin/env python3
"""Minimal streaming chat wrapper for q4lite_generate (zero external deps, stdlib only)."""
import argparse
import json
import os
import re
import subprocess
import sys
import time


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class SimpleQwenTokenizer:
    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = data["model"]["vocab"]
        self.id2tok = {v: k for k, v in self.vocab.items()}
        self.added = {}
        for t in data.get("added_tokens", []):
            self.added[t["content"]] = t["id"]
            self.id2tok[t["id"]] = t["content"]
        self.merges = {}
        for rank, m in enumerate(data["model"].get("merges", [])):
            if isinstance(m, str):
                parts = tuple(m.split(" ", 1))
            else:
                parts = (m[0], m[1])
            if len(parts) == 2:
                self.merges[parts] = rank
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self._split_re = re.compile(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        ) if False else re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\r?\n+|\s+")
        self._added_re = re.compile(
            "(" + "|".join(re.escape(k) for k in sorted(self.added, key=len, reverse=True)) + ")"
        ) if self.added else None

    def _bpe(self, token):
        word = list(token)
        if len(word) <= 1:
            return word
        while True:
            best_pair = None
            best_rank = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.merges.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) == 1:
                break
        return word

    def encode(self, text):
        ids = []
        parts = self._added_re.split(text) if self._added_re else [text]
        for part in parts:
            if not part:
                continue
            if part in self.added:
                ids.append(self.added[part])
                continue
            for piece in self._split_re.findall(part):
                u = "".join(self.b2u[b] for b in piece.encode("utf-8"))
                for tok in self._bpe(u):
                    tid = self.vocab.get(tok)
                    if tid is not None:
                        ids.append(tid)
        return ids

    def decode_token_bytes(self, tid):
        s = self.id2tok.get(tid, "")
        if s in self.added:
            return b""
        return bytes(self.u2b[ch] for ch in s if ch in self.u2b)


def main():
    ap = argparse.ArgumentParser(description="Streaming chat wrapper for q4lite_generate")
    ap.add_argument("--bin", default="./q4lite_generate")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ple", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--system", default="")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--rep-pen", type=float, default=1.05)
    ap.add_argument("--raw", action="store_true", help="Do not wrap in <|im_start|> chat template")
    args = ap.parse_args()

    tok = SimpleQwenTokenizer(args.tokenizer)
    if args.raw:
        full_prompt = args.prompt
    else:
        full_prompt = ""
        if args.system:
            full_prompt += f"<|im_start|>system\n{args.system}<|im_end|>\n"
        full_prompt += f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n"

    prompt_ids = tok.encode(full_prompt)
    if not prompt_ids:
        print("ERROR: empty prompt ids", file=sys.stderr)
        return 1
    env = os.environ.copy()
    env.setdefault("Q4_STREAM", "1")
    env.setdefault("Q4_LRU", "1024")
    env.setdefault("Q4_IOD", "2")
    env.setdefault("OMP_WAIT_POLICY", "ACTIVE")
    if args.rep_pen > 1.0:
        env["Q4_REP_PEN"] = str(args.rep_pen)

    cmd = [
        args.bin,
        args.model,
        ",".join(str(i) for i in prompt_ids),
        str(args.max_tokens),
        "40",
        "1",
        args.ple,
    ]
    print(f"[q4_chat] prompt_toks={len(prompt_ids)} max_tokens={args.max_tokens} rep_pen={args.rep_pen}", flush=True)
    t0 = time.monotonic()
    n_gen = 0
    buf = b""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in proc.stdout:
        if line.startswith("TOK "):
            parts = line.strip().split()
            tid = int(parts[1])
            n_gen += 1
            if tid in (248044, 248046):
                break
            buf += tok.decode_token_bytes(tid)
            try:
                text = buf.decode("utf-8")
                sys.stdout.write(text)
                sys.stdout.flush()
                buf = b""
            except UnicodeDecodeError:
                pass
    rc = proc.wait()
    if buf:
        sys.stdout.write(buf.decode("utf-8", errors="replace"))
    dt = time.monotonic() - t0
    print(f"\n[q4_chat] done rc={rc} gen={n_gen} elapsed={dt:.2f}s avg={n_gen/max(dt,1e-6):.2f} tok/s", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
