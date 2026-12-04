"""Materialize the pinned expanded training tier for the HDF5 benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

from huggingface_hub import hf_hub_download


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-split', type=Path, required=True)
    parser.add_argument('--legacy-cache', type=Path, required=True)
    parser.add_argument('--small-receipt', type=Path, required=True)
    parser.add_argument('--main-receipt', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    small = json.loads(args.small_receipt.read_text())
    expanded = json.loads(args.main_receipt.read_text())
    doc = json.loads(args.legacy_split.read_text())
    cache = args.out / 'cache'
    cache.mkdir(parents=True, exist_ok=True)

    def load(receipt, name, filename):
        path = f"{receipt['prefix']}/{name}/{filename}"
        local = Path(hf_hub_download('think-right/pde-discover', path, repo_type='dataset',
                                     revision=receipt['revision'], cache_dir=args.out / 'downloads'))
        if sha(local) != receipt['hashes'][path]:
            raise ValueError(f'Published file hash mismatch: {path}')
        return local

    def materialize(row):
        name = row['id']
        relative = Path(name) / 'numerical'
        directory = cache / relative
        directory.mkdir(parents=True, exist_ok=True)
        groups = []
        excluded = set()
        for receipt in (small, expanded):
            path = load(receipt, name, 'records.json')
            document = json.loads(path.read_text())
            if receipt is expanded and document['small_records_sha256'] != sha(small_records):
                raise ValueError(f'Small-tier lineage mismatch: {name}')
            if receipt is small:
                small_records = path
                excluded = {tuple(r['coefficients']) for r in document['records']
                            if r['split'] != 'train' and r['split'] != 'initial_condition'}
            records = [r for r in document['records'] if r['split'] == 'train']
            with tarfile.open(load(receipt, name, 'numerical.tar')) as archive:
                for item in records:
                    sim = item.get('sim', item.get('simulation'))
                    filename = f'{sim:04d}.h5'
                    target = directory / filename
                    if not target.is_file() or sha(target) != item['sha256']:
                        temporary = target.with_suffix('.tmp')
                        with archive.extractfile(f'numerical/{filename}') as stream, temporary.open('wb') as handle:
                            shutil.copyfileobj(stream, handle)
                        if sha(temporary) != item['sha256']:
                            raise ValueError(f'Trajectory hash mismatch: {name}/{filename}')
                        temporary.replace(target)
            groups.append(records)
        records = groups[0] + groups[1]
        coefficients = [tuple(r['coefficients']) for r in records]
        if (len(groups[0]) != 64 or len(groups[1]) != 192 or len(set(coefficients)) != 32
                or set(coefficients) & excluded):
            raise ValueError(f'Coefficient coverage or holdout leakage: {name}')
        return dict(row, path=name, coefficients=coefficients,
                    simulation_ids=[r.get('sim', r.get('simulation')) for r in records])

    with ThreadPoolExecutor(max_workers=8) as pool:
        doc['splits']['train'] = list(pool.map(materialize, doc['splits']['train']))
    for role in ('validation', 'test'):
        for row in doc['splits'][role]:
            path = cache / row['path']
            if not path.exists():
                path.symlink_to((args.legacy_cache / row['path']).resolve(strict=True), target_is_directory=True)
    doc['expansion_revisions'] = {'small': small['revision'], 'main': expanded['revision']}
    for label, count in (('small', 64), ('main', 256)):
        training = [dict(row, simulation_ids=row['simulation_ids'][:count],
                         coefficients=row['coefficients'][:count]) for row in doc['splits']['train']]
        target = args.out / f'{label}-split.json'
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(doc, splits=dict(doc['splits'], train=training))))
        temporary.replace(target)
    print('Materialized 5,760 and 23,040 training trajectories and pinned validation splits', flush=True)


if __name__ == '__main__':
    main()
