#!/usr/bin/env python3
"""Combine multiple *_index.json files into a single index.json file.

Run after format_rocket_science_to_webdataset.py, which writes one per shard.
"""

import json
import sys
from pathlib import Path


def combine_indices(directory: str, output_name: str = "index.json"):
    """
    Combine all *_index.json files in a directory into a single index.json.

    Args:
        directory: Path to directory containing *_index.json files
        output_name: Name of the output file (default: index.json)
    """
    dir_path = Path(directory)

    # Find all *_index.json files
    index_files = sorted(dir_path.glob("*_index.json"))

    if not index_files:
        print(f"No *_index.json files found in {directory}")
        return

    print(f"Found {len(index_files)} index files")

    # Combine all entries
    combined_entries = []
    total_samples = 0
    total_duration = 0.0

    for index_file in index_files:
        print(f"Processing {index_file.name}...")
        with open(index_file) as f:
            data = json.load(f)
            combined_entries.extend(data["entries"])
            total_samples += data["total_samples"]
            # Sum up durations from all entries
            for entry in data["entries"]:
                total_duration += entry.get("duration", 0.0)

    # Create combined index
    combined_index = {"total_samples": total_samples, "entries": combined_entries}

    # Write output
    output_path = dir_path / output_name
    with open(output_path, "w") as f:
        json.dump(combined_index, f, indent=2)

    print(f"\nCombined {len(index_files)} files into {output_path}")
    print(f"Total samples: {total_samples}")
    print(f"Total entries: {len(combined_entries)}")
    print(f"Total video length: {total_duration:.2f} seconds ({total_duration / 3600:.2f} hours)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python combine_indices.py <directory> [output_name]")
        sys.exit(1)

    directory = sys.argv[1]
    output_name = sys.argv[2] if len(sys.argv) > 2 else "index.json"

    combine_indices(directory, output_name)
