import os, time, argparse
import numpy as np
import tiktoken
from datasets import load_dataset


class TokenStream:
    def __init__(self, doc_iter, enc, eot, batch_docs, num_threads):
        self.doc_iter = doc_iter
        self.enc = enc
        self.eot = eot
        self.batch_docs = batch_docs
        self.num_threads = num_threads
        self.buf = []

    def _next_docs(self):
        docs = []
        while len(docs) < self.batch_docs:
            try:
                docs.append(next(self.doc_iter)["text"])
            except StopIteration:
                break
        return docs

    def _encode_batch(self, docs):
        try:
            return self.enc.encode_ordinary_batch(docs, num_threads=self.num_threads)
        except AttributeError:
            return [self.enc.encode_ordinary(d) for d in docs]

    def _fill(self, n):
        while len(self.buf) < n:
            docs = self._next_docs()
            if not docs:
                raise SystemExit("token stream exhausted before reaching the requested size")
            for tokens in self._encode_batch(docs):
                self.buf.append(self.eot)
                self.buf.extend(tokens)

    def take(self, n):
        self._fill(n)
        out = np.array(self.buf[:n], dtype=np.uint16)
        del self.buf[:n]
        return out

    def skip(self, n):
        done = 0
        next_report = 100_000_000
        while done < n:
            docs = self._next_docs()
            if not docs:
                break
            for tokens in self._encode_batch(docs):
                done += len(tokens) + 1
            if done >= next_report:
                print(f"  skipped {done:,}/{n:,} tokens")
                next_report += 100_000_000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=os.path.expandvars("$FSCRATCH/data/edu_fineweb10B"))
    parser.add_argument("--num_shards", type=int, default=100,
                        help="100M-token shards to generate (100 = 10B tokens)")
    parser.add_argument("--val_tokens", type=int, default=10_000_000,
                        help="tokens for the validation shard (10M)")
    parser.add_argument("--batch_docs", type=int, default=2000,
                        help="documents tokenized per batch")
    parser.add_argument("--num_threads", type=int, default=8,
                        help="tokenizer threads used per batch")
    parser.add_argument("--data_files", default=None,
                        help="local parquet glob; if omitted, stream from the HF hub")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    shard_size = 100_000_000

    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens['<|endoftext|>']

    if args.data_files:
        print(f"Reading local parquet: {args.data_files}")
        fw = load_dataset("parquet", data_files=args.data_files,
                          split="train", streaming=True)
    else:
        print("Connecting to HuggingFaceFW/fineweb-edu (sample-10BT)...")
        fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT",
                          split="train", streaming=True)
    stream = TokenStream(iter(fw), enc, eot, args.batch_docs, args.num_threads)
    print(f"Tokenizing with {args.num_threads} threads, {args.batch_docs} docs/batch")

    val_path = os.path.join(args.out_dir, "edufineweb_val_000000.npy")
    val_exists = os.path.exists(val_path)

    existing = 0
    while os.path.exists(os.path.join(args.out_dir, f"edufineweb_train_{existing + 1:06d}.npy")):
        existing += 1
    if existing and not val_exists:
        raise SystemExit("found train shards but no validation shard; delete the shards and regenerate")

    if val_exists:
        stream.skip(args.val_tokens)
    if existing:
        print(f"Found {existing} existing train shards; advancing the stream past them")
        stream.skip(existing * shard_size)

    if not val_exists:
        print(f"Generating validation shard ({args.val_tokens:,} tokens)...")
        val_tokens = stream.take(args.val_tokens)
        np.save(val_path, val_tokens)
        print(f"Saved {val_path} ({os.path.getsize(val_path) / (1024 * 1024):.1f} MB)")

    for shard_idx in range(existing + 1, args.num_shards + 1):
        train_path = os.path.join(args.out_dir, f"edufineweb_train_{shard_idx:06d}.npy")
        print(f"Generating train shard {shard_idx}/{args.num_shards} ({shard_size:,} tokens)...")
        t0 = time.time()
        shard_tokens = stream.take(shard_size)
        np.save(train_path, shard_tokens)
        dt = time.time() - t0
        print(f"Saved {train_path} in {dt:.1f}s "
              f"({shard_size / dt:,.0f} tok/s, {os.path.getsize(train_path) / (1024 * 1024):.1f} MB)")

    print("\nDone. Shards written to", args.out_dir)


if __name__ == "__main__":
    main()
