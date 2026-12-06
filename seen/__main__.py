"""Classify a bird photo on the Jetson and print the top five species."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--engine", type=Path, default=Path("best_fp16.engine"))
    parser.add_argument("--labels", type=Path, default=Path("labels.txt"))
    args = parser.parse_args()
    for path in (args.image, args.engine, args.labels):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    import cv2
    from .classifier import SeenClassifier

    frame = cv2.imread(str(args.image))
    if frame is None:
        parser.error(f"Cannot decode image: {args.image}")
    model = SeenClassifier(args.engine, args.labels)
    print(f"Seen in {args.image}:")
    for species, score in model.classify_frame(frame):
        print(f"{score:7.2%}  {species}")


if __name__ == "__main__":
    main()
