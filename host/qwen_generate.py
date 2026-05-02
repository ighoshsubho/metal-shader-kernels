#!/usr/bin/env python3
"""Streaming text generation with the Qwen3-0.6B Metal megakernel.

Usage:
    python qwen_generate.py "What is 2+2?"
    python qwen_generate.py "Explain gravity" -n 200
    python qwen_generate.py "The capital of France is" --raw -n 50
"""

import subprocess, sys, os, argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="?", default="Hello! Who are you?")
    p.add_argument("--max_tokens", "-n", type=int, default=100)
    p.add_argument("--raw", action="store_true", help="no chat template")
    p.add_argument("--weights", default="qwen3_0.6b.bin")
    p.add_argument("--binary", default="./qwen_run")
    args = p.parse_args()

    if not os.path.exists(args.weights):
        print(f"Weights not found: {args.weights}\nRun: python export_qwen_weights.py")
        return

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    if args.raw:
        token_ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    else:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": args.prompt},
        ]
        chat_text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True,
            tokenize=False, enable_thinking=False,
        )
        token_ids = tokenizer.encode(chat_text, add_special_tokens=False)

    print(f"Prompt: {len(token_ids)} tokens", file=sys.stderr)

    cmd = [args.binary, args.weights, str(args.max_tokens)] + [str(t) for t in token_ids]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, bufsize=1)

    generated, prev_text, speed = [], "", None
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("TOK "):
            generated.append(int(line.split()[1]))
            full = tokenizer.decode(generated, skip_special_tokens=True)
            new = full[len(prev_text):]
            if new:
                print(new, end="", flush=True)
            prev_text = full
        elif line.startswith("DONE"):
            speed = line.split()[1]

    proc.wait()
    print(f"\n\n{'─'*50}", file=sys.stderr)
    print(f"{len(generated)} tokens  |  {speed or '?'} tok/s", file=sys.stderr)


if __name__ == "__main__":
    main()
