"""Fetch the official DIAMOND Atari-100k checkpoints + configs (Hugging Face repo eloialonso/diamond). Run once,
on a machine that can reach huggingface.co (it is a ~50 MB download, not compute).

    python scripts/00_download_pretrained.py --games Pong Boxing

If the hub client fails, the files are fetched with plain HTTPS into $DX_RUNS/pretrained/, where every script
looks first. Jobs afterwards never need the network.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dx import agent_io, common  # noqa: E402


def fetch(filename: str) -> Path:
    try:
        return agent_io._hf(filename)
    except Exception as e:  # old hub client, proxy, ... -> plain HTTPS
        dst = common.RUNS / "pretrained" / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{agent_io.HF_REPO}/resolve/main/{filename}"
        print(f"hub client failed ({type(e).__name__}: {e}); downloading {url}")
        urllib.request.urlretrieve(url, dst)
        return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=["Pong", "Boxing"])
    args = ap.parse_args()
    for f in ("atari_100k/config/agent/default.yaml", "atari_100k/config/env/atari.yaml"):
        print(f, "->", fetch(f))
    for g in args.games:
        p = fetch(f"atari_100k/models/{g}.pt")
        print(f"{g}: {p}  ({p.stat().st_size / 1e6:.1f} MB)")
    print("OK - pretrained files are in place")


if __name__ == "__main__":
    main()
