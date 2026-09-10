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
    parser.add_argument("--num_shards", type=int, default=10, help="Shards de 100M tokens a generar (default 10 = 1B tokens)")
    parser.add_argument("--val_tokens", type=int, default=10_000_000, help="Tokens para el shard de validación (10M)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    shard_size = 100_000_000

    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens['<|endoftext|>']

    print(f"Conectando a HuggingFaceFW/fineweb-edu (sample-10BT)...")
    fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    doc_iter = iter(fw)

    # 1. Shard de validación
    val_path = os.path.join(args.out_dir, "edufineweb_val_000000.npy")
    if not os.path.exists(val_path):
        print(f"Generando shard de validación ({args.val_tokens:,} tokens)...")
        val_tokens = []
        while len(val_tokens) < args.val_tokens:
            doc = next(doc_iter)
            val_tokens.extend(tokenize_doc(doc, enc, eot))
        np.save(val_path, np.array(val_tokens[:args.val_tokens], dtype=np.uint16))
        print(f"Guardado {val_path} ({os.path.getsize(val_path)/(1024*1024):.1f} MB)")

    # 2. Shards de entrenamiento (100M tokens cada uno)
    for shard_idx in range(1, args.num_shards + 1):
        train_path = os.path.join(args.out_dir, f"edufineweb_train_{shard_idx:06d}.npy")
        if os.path.exists(train_path):
            print(f"Shard {train_path} ya existe, saltando...")
            continue

        print(f"Generando shard train {shard_idx}/{args.num_shards} ({shard_size:,} tokens)...")
        t0 = time.time()
        shard_tokens = []
        while len(shard_tokens) < shard_size:
            doc = next(doc_iter)
            shard_tokens.extend(tokenize_doc(doc, enc, eot))
        
        np.save(train_path, np.array(shard_tokens[:shard_size], dtype=np.uint16))
        dt = time.time() - t0
        print(f"Guardado {train_path} en {dt:.1f}s ({shard_size/dt:,.0f} tok/s, {os.path.getsize(train_path)/(1024*1024):.1f} MB)")

    print("\n¡Listo! Shards preparados en", args.out_dir)

if __name__ == "__main__":
    main()
