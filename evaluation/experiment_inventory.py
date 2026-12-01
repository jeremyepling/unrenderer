"""Inventory committed experiment documents across local branches; never infer findings."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote


def git(*args):
    return subprocess.check_output(['git', *args], text=True, encoding='utf-8').strip()


def inventory():
    refs = git('for-each-ref', '--format=%(refname:short)', 'refs/heads').splitlines()
    docs = {}
    heads = {}
    for ref in refs:
        commit = git('rev-parse', ref)
        heads[ref] = commit
        for row in git('ls-tree', '-r', commit, '--', 'experiments').splitlines():
            meta, path = row.split('\t', 1)
            if not path.lower().endswith('.md') or path in ('experiments/LEARNINGS.md', 'experiments/EXPERIMENT_INDEX.md'):
                continue
            blob = meta.split()[2]
            key = (path, blob)
            entry = docs.setdefault(key, dict(path=path, blob=blob, commit=commit, branches=[],
                url=f'https://github.com/jeremyepling/unrenderer/blob/{commit}/{quote(path)}', status='discovered-not-reassessed'))
            entry['branches'].append(ref)
    return dict(scope='Committed Markdown under experiments on local branches; no fetch, no raw data or sealed examples read. Branch heads are not proof of publication. Discovery is not evidence review.',
                heads=heads, documents=sorted(docs.values(), key=lambda r:(r['path'], r['blob'])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args=p.parse_args()
    data=inventory()
    args.out.mkdir(parents=True, exist_ok=True)
    raw=json.dumps(data, indent=2)+'\n'
    (args.out/'experiment-index.json').write_text(raw, encoding='utf-8')
    lines=['# Experiment document index', '', data['scope'], '',
           'Generated with `python -m evaluation.experiment_inventory --out experiments`.', '',
           'Use [LEARNINGS.md](LEARNINGS.md) for assessed findings. Different revisions of the same path remain separate.', '',
           '| Report | Branches | Revision |', '| --- | --- | --- |']
    for row in data['documents']:
        lines.append(f"| [{row['path']}]({row['url']}) | {', '.join(row['branches'])} | `{row['commit'][:8]}` |")
    (args.out/'EXPERIMENT_INDEX.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(dict(branches=len(data['heads']), document_versions=len(data['documents']), sha256=hashlib.sha256(raw.encode()).hexdigest())))


if __name__ == '__main__':
    main()
