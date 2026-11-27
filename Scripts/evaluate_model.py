"""Command-line wrapper for held-out test-set evaluation."""

import argparse
import json

from sentiment_ai.evaluation.evaluation_report import evaluate_model
from sentiment_ai.utils.logging_config import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=None, help="Optional path to a saved Keras model"
    )
    arguments = parser.parse_args()
    configure_logging()
    print(json.dumps(evaluate_model(arguments.model), indent=2))


if __name__ == "__main__":
    main()
