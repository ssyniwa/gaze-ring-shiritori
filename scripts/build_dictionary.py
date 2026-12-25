from collections import Counter
import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize English word list for Shiritori.")
    parser.add_argument("--input", default="data/words_en.txt")
    parser.add_argument("--output", default="data/words_en.txt")
    parser.add_argument("--min-len", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=16)
    args = parser.parse_args()

    src = Path(args.input)
    raw_lines = src.read_text(encoding="utf-8", errors="ignore").splitlines()

    cleaned = sorted({
        line.strip().lower()
        for line in raw_lines
        if line.strip().isalpha() and args.min_len <= len(line.strip()) <= args.max_len
    })

    dst = Path(args.output)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(cleaned) + "\n", encoding="utf-8")

    starts = Counter(w[0] for w in cleaned)
    ends = Counter(w[-1] for w in cleaned)
    missing_starts = [chr(c) for c in range(ord("a"), ord("z") + 1) if starts[chr(c)] == 0]

    print(f"Saved {len(cleaned)} words -> {dst}")
    if missing_starts:
        print(f"WARNING: missing start letters: {', '.join(missing_starts)}")
    print("Hard-ending counts (x, z, q, j, y, k):", {ch: ends[ch] for ch in "xzqjyk"})


if __name__ == "__main__":
    main()
