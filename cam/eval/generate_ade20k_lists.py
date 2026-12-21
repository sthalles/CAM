"""Generate ADE20K_object150_{train,val}.txt image index lists for `cam.data.datasets.ADE20K`."""

import argparse
import os


def generate_list(root_dir: str, split_folder_name: str, output_filename: str) -> None:
    image_dir = os.path.join(root_dir, "images", split_folder_name)
    output_path = os.path.join(root_dir, output_filename)

    if not os.path.exists(image_dir):
        raise FileNotFoundError(f"ADE20K image directory not found: {image_dir}")

    lines = [
        os.path.join(split_folder_name, filename)
        for filename in sorted(os.listdir(image_dir))
        if filename.endswith((".jpg", ".jpeg", ".png"))
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved {len(lines)} entries to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser("Generate ADE20K train/val split lists")
    parser.add_argument(
        "--root",
        default="/scratch/project_465003462/thalles/data/ADEChallengeData2016",
        help="Path to extracted ADEChallengeData2016 directory",
    )
    args = parser.parse_args()
    generate_list(args.root, "training", "ADE20K_object150_train.txt")
    generate_list(args.root, "validation", "ADE20K_object150_val.txt")


if __name__ == "__main__":
    main()
