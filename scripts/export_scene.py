#!/usr/bin/env python3
from __future__ import annotations
import argparse
from hssd_generator import export_scene

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-v4", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    for path in export_scene(args.dataset_v4, args.output):
        print(path)

if __name__ == "__main__":
    main()
