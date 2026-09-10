import os, time, argparse
import numpy as np
import tiktoken
from datasets import load_dataset

def tokenize_doc(doc, enc, eot):
    tokens = [eot]
    tokens.extend(enc.encode_ordinary(doc["text"]))
    return tokens

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=os.path.expandvars("$FSCRATCH/data/edu_fineweb10B"))
    parser.add_argument("--num_shards", type=int, default=10, help="100M-token shards to generate (default 10 = 1B tokens)")
    parser.add_argument("--val_tokens", type=int, default=10_000_000, help="tokens for the validation shard (10M)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    shard_size = 100_000_000

    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens['<|endoftext|>']

    print(f"Connecting to HuggingFaceFW/fineweb-edu (sample-10BT)...")
    fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    doc_iter = iter(fw)

    # 1. Validation shard
    val_path = os.path.join(args.out_dir, "edufineweb_val_000000.npy")
    if not os.path.exists(val_path):
        print(f"Generating validation shard ({args.val_tokens:,} tokens)...")
        val_tokens = []
        while len(val_tokens) < args.val_tokens:
            doc = next(doc_iter)
            val_tokens.extend(tokenize_doc(doc, enc, eot))
        np.save(val_path, np.array(val_tokens[:args.val_tokens], dtype=np.uint16))
        print(f"Saved {val_path} ({os.path.getsize(val_path)/(1024*1024):.1f} MB)")

    # 2. Training shards (100M tokens each)
    for shard_idx in range(1, args.num_shards + 1):
        train_path = os.path.join(args.out_dir, f"edufineweb_train_{shard_idx:06d}.npy")
        if os.path.exists(train_path):
            print(f"Shard {train_path} already exists, skipping...")
            continue

        print(f"Generating train shard {shard_idx}/{args.num_shards} ({shard_size:,} tokens)...")
        t0 = time.time()
        shard_tokens = []
        while len(shard_tokens) < shard_size:
            doc = next(doc_iter)
            shard_tokens.extend(tokenize_doc(doc, enc, eot))
        
        np.save(train_path, np.array(shard_tokens[:shard_size], dtype=np.uint16))
        dt = time.time() - t0
        print(f"Saved {train_path} in {dt:.1f}s ({shard_size/dt:,.0f} tok/s, {os.path.getsize(train_path)/(1024*1024):.1f} MB)")

    print("\nDone. Shards written to", args.out_dir)

if __name__ == "__main__":
    main()
