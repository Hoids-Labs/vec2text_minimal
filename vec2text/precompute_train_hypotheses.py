"""Precompute training hypotheses for corrector training.

Usage:
    python -m vec2text.precompute_train_hypotheses \
        --checkpoint ./saves/gtr-1 \
        --start_idx 0 --num_samples 136772 \
        --out_dir ./msmarco_msl128_hypotheses
"""

import argparse
import glob
import os

import datasets
import tqdm

from vec2text import analyze_utils


def precompute(checkpoint: str, start_idx: int, num_samples: int, out_dir: str):
    out_path = os.path.join(out_dir, f"msmarco_{num_samples}_{start_idx}.arrow")
    if os.path.exists(out_path):
        print("already precomputed; exiting")
        return
    # load the previously-trained hypothesizer model
    _exp, trainer = analyze_utils.load_experiment_and_trainer(
        checkpoint,
        do_eval=False,
        max_seq_length=128,
        use_less_data=-1,
    )

    end_idx = min(len(trainer.train_dataset), start_idx + num_samples)
    print("Original length:", len(trainer.train_dataset))
    trainer.train_dataset = trainer.train_dataset.select(range(start_idx, end_idx))
    print("Sampled length:", len(trainer.train_dataset))
    hypothesis_path = trainer.precompute_hypotheses()
    os.symlink(hypothesis_path, out_path)
    print(
        f"precomputed {num_samples} samples from msmarco from idx {start_idx} and saved to {out_path}"
    )


def gather(out_dir: str):
    n_samples = 136772  # gather all files that have this many samples
    files = sorted(glob.glob(os.path.join(out_dir, f"msmarco_{n_samples}_*")))
    gathered_dataset_path = os.path.join(out_dir, "msmarco_full.cache")
    datasets_list = []
    print(f"found {len(files)} files to concatenate.")
    print(f"\t first three: {files[:3]}")
    for f in tqdm.tqdm(files, desc="loading datasets"):
        datasets_list.append(datasets.Dataset.load_from_disk(f))
    print("concatenating")
    full_dataset = datasets.concatenate_datasets(datasets_list)
    print("and...saving.")
    full_dataset.save_to_disk(gathered_dataset_path)
    print(f"gathered {len(datasets_list)} and saved to {gathered_dataset_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="precompute MSMARCO hypotheses")
    parser.add_argument("--start_idx", type=int, required=True, help="Starting index")
    parser.add_argument(
        "--num_samples", type=int, required=True, help="Number of samples"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=False,
        default=None,
        help="Local checkpoint folder / HF model id of the hypothesizer model",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=False,
        default="./msmarco_msl128_hypotheses",
        help="Directory for precomputed hypothesis shards",
    )
    parser.add_argument(
        "--work",
        type=str,
        required=False,
        default="precompute",
        choices=["precompute", "gather"],
        help="type of work to do",
    )

    args = parser.parse_args()

    if args.work == "precompute":
        if not args.checkpoint:
            parser.error("--checkpoint is required when --work precompute")
        precompute(args.checkpoint, args.start_idx, args.num_samples, args.out_dir)
    else:
        gather(args.out_dir)
