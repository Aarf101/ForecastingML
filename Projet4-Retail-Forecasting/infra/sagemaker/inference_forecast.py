"""Étape Batch Transform explicite : prévisions, qualité et publication atomique."""

import argparse

from infra.sagemaker.lifecycle import forecast_prepared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-key", required=True)
    args = parser.parse_args(argv)
    forecast_prepared(args.context_key)


if __name__ == "__main__":
    main()
