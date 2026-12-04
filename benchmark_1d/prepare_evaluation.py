"""Materialize the verified evaluation release next to expanded training data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tarfile

from huggingface_hub import hf_hub_download
from .prepare_expanded import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    manifest = receipt['manifest']
    assert manifest['dimension'] == 1 and manifest['training_count'] == 23040

    def get(path):
        key = f"{receipt['prefix']}/{path}"
        result = Path(hf_hub_download('think-right/pde-discover', key, repo_type='dataset',
                                      revision=receipt['revision'], cache_dir=args.data/'downloads'))
        if sha(result) != receipt['hashes'][key]:
            raise ValueError(f'Published hash differs for {key}')
        return result

    def obtain(task):
        role, row = task
        name = row['id']
        prefix = f'{role}/{name}'
        assert manifest['splits'][role][name] == 64
        relative = Path('evaluation') / role / name
        directory = args.data / 'cache' / relative / 'numerical'
        directory.mkdir(parents=True, exist_ok=True)
        metadata = json.loads(get(f'{prefix}/records.json').read_text())['records']
        assert len(metadata)==64 and len({tuple(v['coefficients']) for v in metadata})==8
        with tarfile.open(get(f'{prefix}/numerical.tar')) as archive:
            for item in metadata:
                filename = f"{item['sim']:04d}.h5"
                output = directory/filename
                if not output.is_file() or sha(output)!=item['sha256']:
                    temporary = output.with_suffix('.tmp')
                    with archive.extractfile(f'numerical/{filename}') as stream:
                        temporary.write_bytes(stream.read())
                    if sha(temporary)!=item['sha256']:
                        raise ValueError(f'Corrupt trajectory: {prefix}/{filename}')
                    temporary.replace(output)
        return dict(row, path=str(relative), simulation_ids=[r['sim'] for r in metadata],
                    coefficients=[r['coefficients'] for r in metadata])

    main = json.loads((args.data/'main-split.json').read_text())
    assert main['expansion_revisions']['main']==manifest['train_revision']
    evaluated={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for role in ('validation','test'):
            evaluated[role]=list(pool.map(obtain, ((role,r) for r in main['splits'][role])))
            assert len(evaluated[role])==30
    for tier, count in [('small',5760),('main',23040)]:
        doc=json.loads((args.data/f'{tier}-split.json').read_text())
        assert sum(len(r['simulation_ids']) for r in doc['splits']['train'])==count
        doc['splits'].update(evaluated)
        doc['evaluation_revision']=receipt['revision']
        target=args.data/f'{tier}-evaluation-split.json'
        temp=target.with_suffix('.tmp')
        temp.write_text(json.dumps(doc))
        temp.replace(target)
    print('Verified 23,040 train / 1,920 validation / 1,920 test trajectories',flush=True)


if __name__=='__main__':
    main()
