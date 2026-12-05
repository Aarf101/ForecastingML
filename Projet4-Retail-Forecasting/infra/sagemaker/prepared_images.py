"""Construit les images préparées depuis un contexte minimal sans credentials."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import tarfile
import io
import hashlib
from pathlib import Path

from infra.sagemaker.launch import IMAGE
from retail_forecast.config import ROOT


def build(kind, lock, tag, base_image=IMAGE):
    """Exige des versions gelées et ne transmet jamais le dépôt entier à Docker."""
    lines = [line.strip() for line in Path(lock).read_text().splitlines()
             if line.strip() and not line.lstrip().startswith('#')]
    if not lines or any(not re.fullmatch(r'[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+', line)
                        for line in lines):
        raise ValueError('lock requis : uniquement des dépendances nom==version, sans URL ni options')
    if kind not in ('serving', 'processing'):
        raise ValueError('type image inconnu')
    # Le projet local se construit depuis les sources, jamais depuis un homonyme PyPI.
    lines = [line for line in lines if re.split(r'==', line)[0].lower().replace('_', '-')
             != 'retail-forecast']
    with tempfile.TemporaryDirectory(prefix='retail-image-') as folder:
        context = Path(folder)
        (context / 'runtime-lock.txt').write_text('\n'.join(lines) + '\n')
        shutil.copyfile(ROOT / f'infra/sagemaker/Dockerfile.{kind}', context / 'Dockerfile')
        if kind == 'serving':
            shutil.copyfile(ROOT / 'infra/sagemaker/requirements.txt', context / 'requirements.txt')
        else:
            for name in ('pyproject.toml', 'README.md'):
                shutil.copyfile(ROOT / name, context / name)
            for path in (ROOT / 'src').rglob('*.py'):
                destination = context / path.relative_to(ROOT)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
        subprocess.run(['docker', 'build', '--provenance=false', '--build-arg', f'BASE_IMAGE={base_image}',
                        '-t', tag, str(context)], check=True)


def sagemaker_manifest(ecr, repository, source_tag, target_tag):
    """Publie un manifeste Docker V2 amd64, sans toucher aux couches validées."""
    def read(image_id):
        result = ecr.batch_get_image(repositoryName=repository, imageIds=[image_id])
        if result.get('failures') or len(result.get('images', [])) != 1:
            raise ValueError('manifeste ECR absent ou ambigu')
        return json.loads(result['images'][0]['imageManifest'])
    manifest = read({'imageTag': source_tag})
    if 'manifests' in manifest:
        matches = [m for m in manifest['manifests']
                   if m.get('platform', {}).get('architecture') == 'amd64'
                   and m.get('platform', {}).get('os') == 'linux']
        if len(matches) != 1:
            raise ValueError('une seule image linux/amd64 requise')
        manifest = read({'imageDigest': matches[0]['digest']})
    media = 'application/vnd.docker.distribution.manifest.v2+json'
    manifest['mediaType'] = media
    if manifest['config']['mediaType'] == 'application/vnd.oci.image.config.v1+json':
        manifest['config']['mediaType'] = 'application/vnd.docker.container.image.v1+json'
    for layer in manifest['layers']:
        if layer['mediaType'] == 'application/vnd.oci.image.layer.v1.tar+gzip':
            layer['mediaType'] = 'application/vnd.docker.image.rootfs.diff.tar.gzip'
        elif layer['mediaType'] != 'application/vnd.docker.image.rootfs.diff.tar.gzip':
            raise ValueError('compression de couche non prise en charge par le runtime validé')
    result = ecr.put_image(repositoryName=repository, imageTag=target_tag,
        imageManifest=json.dumps(manifest, separators=(',', ':')), imageManifestMediaType=media)
    return result['image']['imageId']['imageDigest']


def verify_serving(image, model_dir, input_file, base_image=IMAGE):
    """Compare strictement P50/P10/P90 avec le handler immuable du modèle fourni."""
    script = '''
import importlib.util, json, pathlib, subprocess, sys
root = pathlib.Path('/model')
subprocess.run([sys.executable, '-m', 'pip', 'install', '--break-system-packages',
                '-q', '-r', str(root / 'requirements.txt')], check=True)
spec = importlib.util.spec_from_file_location('handler', root / 'code/inference.py')
handler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handler)
model = handler.model_fn(str(root))
rows = [json.loads(line) for line in pathlib.Path('/input.jsonl').read_text().splitlines() if line.strip()]
if not rows or {int(row['horizon']) for row in rows} != set(model['models']):
    raise ValueError('Le jeu de comparaison doit couvrir tous les horizons du modèle')
if model.get('quantiles') and not all(row.get('return_quantiles') is True for row in rows):
    raise ValueError('La comparaison doit inclure P10/P90')
prediction = handler.predict_fn(rows, model)
print('RETAIL_RESULT=' + json.dumps(prediction, allow_nan=False))
'''
    outputs = []
    for candidate in (base_image, image):
        command = ['docker', 'run', '--rm', '--entrypoint', 'python3',
                   '--mount', f'type=bind,src={Path(model_dir).resolve()},dst=/model,readonly',
                   '--mount', f'type=bind,src={Path(input_file).resolve()},dst=/input.jsonl,readonly']
        if candidate == image:
            command += ['--network', 'none']
        result = subprocess.run([*command, candidate, '-c', script], check=True,
                                capture_output=True, text=True)
        values = [line.removeprefix('RETAIL_RESULT=') for line in result.stdout.splitlines()
                  if line.startswith('RETAIL_RESULT=')]
        if len(values) != 1:
            raise ValueError('résultat de comparaison absent ou ambigu')
        outputs.append(json.loads(values[0]))
    if outputs[0] != outputs[1]:
        raise ValueError('prédictions différentes : ne pas activer cette image')
    return {'predictions': len(outputs[0]), 'exact_match': True, 'candidate': image,
            'prediction_sha256': hashlib.sha256(json.dumps(outputs[0], sort_keys=True).encode()).hexdigest(),
            'reference': base_image}


def verify_serving_http(image, model_dir, input_file, expected_sha256):
    """Teste le vrai serveur AWS et son packaging du handler, sans réseau externe."""
    script = '''
import json, pathlib, shutil, subprocess, time, urllib.request
shutil.copytree('/reference-model', '/opt/ml/model', dirs_exist_ok=True)
with open('/tmp/serving.log', 'w') as log:
    server = subprocess.Popen(['serve'], stdout=log, stderr=subprocess.STDOUT)
    try:
        ready = False
        for attempt in range(120):
            if server.poll() is not None:
                break
            try:
                with urllib.request.urlopen('http://127.0.0.1:8080/ping', timeout=2) as response:
                    ready = response.status == 200
            except Exception:
                pass
            if ready:
                break
            time.sleep(1)
        if not ready:
            raise RuntimeError(pathlib.Path('/tmp/serving.log').read_text()[-5000:])
        request = urllib.request.Request('http://127.0.0.1:8080/invocations',
            data=pathlib.Path('/input.jsonl').read_bytes(),
            headers={'Content-Type': 'application/json', 'Accept': 'application/json'})
        with urllib.request.urlopen(request, timeout=240) as response:
            result = json.load(response)
        print('RETAIL_HTTP=' + json.dumps(result, allow_nan=False))
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
'''
    command = ['docker', 'run', '--rm', '--network', 'none', '--entrypoint', 'python3',
        '--env', 'SAGEMAKER_PROGRAM=inference.py',
        '--env', 'SAGEMAKER_SUBMIT_DIRECTORY=/opt/ml/model/code',
        '--env', 'SAGEMAKER_REQUIREMENTS=/opt/ml/model/requirements.txt',
        '--env', 'PIP_BREAK_SYSTEM_PACKAGES=1',
        '--mount', f'type=bind,src={Path(model_dir).resolve()},dst=/reference-model,readonly',
        '--mount', f'type=bind,src={Path(input_file).resolve()},dst=/input.jsonl,readonly',
        image, '-c', script]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    values = [json.loads(line.removeprefix('RETAIL_HTTP=')) for line in result.stdout.splitlines()
              if line.startswith('RETAIL_HTTP=')]
    if len(values) != 1 or hashlib.sha256(json.dumps(values[0], sort_keys=True).encode()).hexdigest() != expected_sha256:
        raise ValueError('le serveur HTTP ne reproduit pas les prédictions validées')
    return {'http_startup': 'PASSED', 'network_disabled': True, 'predictions': len(values[0])}


def verify_processing(image, model_dir, sales_file, input_file):
    """Exige des features exactement identiques, avec le code versionné courant."""
    from infra.aws.workflows import bundle

    script = '''
import json, pathlib, sys
root = pathlib.Path('/source')
sys.path[:0] = [str(root / 'src'), str(root)]
from infra.sagemaker.lifecycle_bootstrap import dependencies_ready
if not dependencies_ready(root):
    raise ValueError('Image Processing incomplète')
import pandas as pd
from infra.sagemaker.batch_transform import build_inference_rows
metadata = json.loads(pathlib.Path('/model/metadata.json').read_text())
rows = build_inference_rows(pd.read_parquet('/sales.parquet'), metadata['features'],
                            metadata['horizons'], levels=metadata['categorical_levels'])
columns = ['store_id', 'item_id', 'date', 'horizon', 'target_date', *metadata['features']]
if metadata.get('quantiles'):
    rows['return_quantiles'] = True
    columns.append('return_quantiles')
rows['date'] = rows['date'].astype(str)
rows['target_date'] = rows['target_date'].astype(str)
print('RETAIL_FEATURES=' + json.dumps(rows[columns].to_dict('records'), default=float, allow_nan=False))
'''
    with tempfile.TemporaryDirectory(prefix='retail-features-check-') as folder:
        with tarfile.open(fileobj=io.BytesIO(bundle()), mode='r:gz') as archive:
            archive.extractall(folder, filter='data')
        command = ['docker', 'run', '--rm', '--network', 'none', '--entrypoint', 'python3']
        for source, target in ((folder, '/source'), (model_dir, '/model'), (sales_file, '/sales.parquet')):
            command += ['--mount', f'type=bind,src={Path(source).resolve()},dst={target},readonly']
        result = subprocess.run([*command, image, '-c', script], check=True,
                                capture_output=True, text=True)
    values = [line.removeprefix('RETAIL_FEATURES=') for line in result.stdout.splitlines()
              if line.startswith('RETAIL_FEATURES=')]
    expected = [json.loads(line) for line in Path(input_file).read_text().splitlines() if line.strip()]
    if len(values) != 1 or not expected or json.loads(values[0]) != expected:
        raise ValueError('features différentes : ne pas activer cette image')
    return {'feature_rows': len(expected), 'exact_match': True, 'candidate': image}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['serving', 'processing'])
    parser.add_argument('--lock', required=True, type=Path)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--base-image', default=IMAGE)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--sales', type=Path)
    args = parser.parse_args(argv)
    if args.kind == 'serving' and (not args.model_dir or not args.input):
        parser.error('serving exige --model-dir et --input pour vérifier les prédictions')
    if args.kind == 'processing' and (not args.model_dir or not args.input or not args.sales):
        parser.error('processing exige --model-dir, --input et --sales pour vérifier les features')
    build(args.kind, args.lock, args.tag, args.base_image)
    if args.kind == 'serving':
        result = verify_serving(args.tag, args.model_dir, args.input, args.base_image)
        result.update(verify_serving_http(args.tag, args.model_dir, args.input, result['prediction_sha256']))
        print(json.dumps(result))
    else:
        print(json.dumps(verify_processing(args.tag, args.model_dir, args.sales, args.input)))


if __name__ == '__main__':
    main()
