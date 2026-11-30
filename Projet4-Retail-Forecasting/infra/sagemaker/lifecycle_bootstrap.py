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
    module = 'infra.aws.streaming_replay' if sys.argv[1:2] == ['streaming'] else 'infra.sagemaker.lifecycle'
    arguments = sys.argv[2:] if sys.argv[1:2] == ['streaming'] else sys.argv[1:]
    subprocess.run([sys.executable, '-m', module, *arguments],
                   cwd=root, check=True)


if __name__ == '__main__':
    main()
