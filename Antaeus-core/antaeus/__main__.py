"""Command line entry point for the core model."""
import argparse
import json
from .cli import register, run


def save(path, data):
    with path.open('x', encoding='utf8') as output:
        json.dump(data, output, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description='Antaeus training and inference')
    register(parser.add_subparsers(dest='action', required=True))
    run(parser.parse_args(), save)


if __name__ == '__main__':
    main()
