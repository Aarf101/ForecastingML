"""Amorce du conteneur Processing, sans embarquer de secret ni de fichier .env."""

import subprocess
import sys
import tarfile
from pathlib import Path


def main():
    root = Path('/tmp/retail-runtime')
    root.mkdir(exist_ok=True)
    with tarfile.open('/opt/ml/processing/input/bundle/runtime.tar.gz') as archive:
        archive.extractall(root, filter='data')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--break-system-packages',
                    '-q', '-e', str(root) + '[llm]', 'boto3>=1.36', 'sagemaker>=2.214,<3'], check=True)
    command = sys.argv[1:2]
    modules = {
        'streaming': 'infra.aws.streaming_replay',
        'inference-features': 'infra.sagemaker.inference_features',
        'inference-forecast': 'infra.sagemaker.inference_forecast',
    }
    module = modules.get(command[0], 'infra.sagemaker.lifecycle') if command else 'infra.sagemaker.lifecycle'
    arguments = sys.argv[2:] if command and command[0] in modules else sys.argv[1:]
    subprocess.run([sys.executable, '-m', module, *arguments],
                   cwd=root, check=True)


if __name__ == '__main__':
    main()
