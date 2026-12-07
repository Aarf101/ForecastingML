"""Amorce du conteneur Processing, sans embarquer de secret ni de fichier .env."""

import subprocess
import sys
import tarfile
import runpy
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def dependencies_ready(root):
    """Évite pip uniquement lorsque chaque exigence du projet est déjà satisfaite."""
    import tomllib
    from packaging.requirements import Requirement

    project = tomllib.loads((root / 'pyproject.toml').read_text())['project']
    requirements = (project['dependencies'] + project['optional-dependencies']['aws']
                    + project['optional-dependencies']['llm'])
    for text in requirements:
        requirement = Requirement(text)
        if requirement.marker and not requirement.marker.evaluate():
            continue
        try:
            installed = version(requirement.name)
        except PackageNotFoundError:
            return False
        if installed not in requirement.specifier:
            return False
    return True


def main():
    root = Path('/tmp/retail-runtime')
    root.mkdir(exist_ok=True)
    with tarfile.open('/opt/ml/processing/input/bundle/runtime.tar.gz') as archive:
        archive.extractall(root, filter='data')
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    # Les features utilisent les bibliothèques numériques de l'image AWS
    # validée ; ne pas installer ici le SDK d'entraînement ou le backend LLM.
    if mode != 'inference-features' and not dependencies_ready(root):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--break-system-packages',
                        '-q', '-e', str(root) + '[aws,llm]'], check=True)
    modules = {'streaming': 'infra.aws.streaming_replay',
               'inference-features': 'infra.sagemaker.inference_features',
               'inference-forecast': 'infra.sagemaker.inference_forecast'}
    module = modules.get(mode, 'infra.sagemaker.lifecycle')
    arguments = sys.argv[2:] if mode in modules else sys.argv[1:]
    # Le code versionné téléchargé prime toujours sur celui de l'image préparée.
    sys.path[:0] = [str(root / 'src'), str(root)]
    sys.argv = [module, *arguments]
    runpy.run_module(module, run_name='__main__')


if __name__ == '__main__':
    main()
