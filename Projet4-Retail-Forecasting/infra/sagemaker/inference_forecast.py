"""Étape Batch Transform explicite : prévisions, qualité et publication atomique."""

import argparse

from infra.sagemaker.lifecycle import forecast_prepared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-key")
    parser.add_argument("--completed-transform", action='store_true')
    parser.add_argument("--encoded-request")
    args = parser.parse_args(argv)
    options = {}
    if args.encoded_request:
        import base64
        import json
        request = json.loads(base64.b64decode(args.encoded_request, validate=True))
        args.context_key = request['context_key']
        options = {'publish_result': request.get('publish_result', True),
                   'generate_ai_report': request.get('ai_report', False)}
        if any(type(v) is not bool for v in options.values()):
            parser.error('ai_report et publish_result doivent être des booléens')
    if not args.context_key:
        parser.error('--context-key requis')
    forecast_prepared(args.context_key, completed_transform=args.completed_transform, **options)


if __name__ == "__main__":
    main()
