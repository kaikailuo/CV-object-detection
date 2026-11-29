"""Use the local official archive; never download or expand the full dataset."""

import argparse
import logging
from pathlib import Path

from cv_object_detection.datasets.sampling import prepare_sample

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=ROOT / "data/raw/VOCtrainval_06-Nov-2007.tar"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data/samples/voc2007")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2007)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    prepare_sample(args.archive, args.output, count=args.count, seed=args.seed)


if __name__ == "__main__":
    main()
