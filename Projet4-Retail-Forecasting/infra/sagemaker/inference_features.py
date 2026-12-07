"""Étape Processing explicite : features du delta quotidien pour l'inférence."""

import argparse

from infra.sagemaker.lifecycle import prepare_inference
from retail_forecast.config import SETTINGS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-key", required=True)
    parser.add_argument("--transform-name")
    args = parser.parse_args(argv)
    prepare_inference(args.context_key, curated_prefix=SETTINGS.curated_prefix,
                      transform_name=args.transform_name)


if __name__ == "__main__":
    main()
