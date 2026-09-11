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
    parser.add_argument("--num_shards", type=int, default=100,
                        help="100M-token shards to generate (100 = 10B tokens)")
    parser.add_argument("--val_tokens", type=int, default=10_000_000,
                        help="tokens for the validation shard (10M)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    shard_size = 100_000_000

    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens['<|endoftext|>']

    print("Connecting to HuggingFaceFW/fineweb-edu (sample-10BT)...")
    fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT",
                      split="train", streaming=True)
    doc_iter = iter(fw)

    def advance(tokens):
        done = 0
        next_report = 100_000_000
        while done < tokens:
            doc = next(doc_iter)
            done += len(tokenize_doc(doc, enc, eot))
            if done >= next_report:
                print(f"  skipped {done:,}/{tokens:,} tokens")
                next_report += 100_000_000

    val_path = os.path.join(args.out_dir, "edufineweb_val_000000.npy")
    val_exists = os.path.exists(val_path)

    existing = 0
    while os.path.exists(os.path.join(args.out_dir, f"edufineweb_train_{existing + 1:06d}.npy")):
        existing += 1
    if existing and not val_exists:
        raise SystemExit("found train shards but no validation shard; delete the shards and regenerate")

    if val_exists:
        advance(args.val_tokens)
    if existing:
        print(f"Found {existing} existing train shards; advancing the stream past them")
        advance(existing * shard_size)

    if not val_exists:
        print(f"Generating validation shard ({args.val_tokens:,} tokens)...")
        val_tokens = []
        while len(val_tokens) < args.val_tokens:
            doc = next(doc_iter)
            val_tokens.extend(tokenize_doc(doc, enc, eot))
        np.save(val_path, np.array(val_tokens[:args.val_tokens], dtype=np.uint16))
        print(f"Saved {val_path} ({os.path.getsize(val_path) / (1024 * 1024):.1f} MB)")

    for shard_idx in range(existing + 1, args.num_shards + 1):
        train_path = os.path.join(args.out_dir, f"edufineweb_train_{shard_idx:06d}.npy")
        print(f"Generating train shard {shard_idx}/{args.num_shards} ({shard_size:,} tokens)...")
        t0 = time.time()
        shard_tokens = []
        while len(shard_tokens) < shard_size:
            doc = next(doc_iter)
            shard_tokens.extend(tokenize_doc(doc, enc, eot))
        np.save(train_path, np.array(shard_tokens[:shard_size], dtype=np.uint16))
        dt = time.time() - t0
        print(f"Saved {train_path} in {dt:.1f}s "
              f"({shard_size / dt:,.0f} tok/s, {os.path.getsize(train_path) / (1024 * 1024):.1f} MB)")

    print("\nDone. Shards written to", args.out_dir)


if __name__ == "__main__":
    main()
