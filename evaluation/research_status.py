"""Render the curated research map with Git branch receipts; never infer run outcomes."""
import argparse
import json
from pathlib import Path
import subprocess


def revision(branch):
    p = subprocess.run(['git', 'rev-parse', '--verify', branch], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def render(data):
    tracks = {r['id']: r for r in data['tracks']}
    assert len(tracks) == len(data['tracks']), 'Duplicate track IDs'
    states = {'planned', 'running', 'completed', 'blocked', 'superseded'}
    lines = ['# Research status', '', data['scope'], '',
             'Read [LEARNINGS.md](LEARNINGS.md) for confidence and counterevidence, [EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md) for historical receipts, and [issue 2](https://github.com/jeremyepling/unrenderer/issues/2) for current discussion.', '',
             'Workstreams are research questions, not a commitment to separate models. A branch is a code workspace, not a success verdict. Run status and adoption are recorded separately.', '',
             '## Workstreams', '', '| Workstream | Question | This round |', '| --- | --- | --- |']
    for t in data['tracks']:
        lines.append(f"| {t['name']} | {t['question']} | {t['current']} |")
    lines += ['', '## Experiments and branches', '',
              '| Experiment / workstream | Run status / weights | Branch and snapshot | Decision | Evidence / next step |',
              '| --- | --- | --- | --- | --- |']
    ids=set()
    for e in data['experiments']:
        assert e['id'] not in ids, 'Duplicate experiment ID'
        ids.add(e['id'])
        assert e['status'] in states and all(t in tracks for t in e['tracks']), 'Unknown status/track'
        assert isinstance(e['trained_weights'], bool)
        sha=revision(e['branch'])
        branch=f"`{e['branch']}` ({sha[:8] if sha else 'not local'})"
        # A local head is a snapshot, not proof of publication or completed work.
        topics=', '.join(tracks[t]['name'] for t in e['tracks'])
        evidence='; '.join(f"[{r['label']}]({r['url']})" for r in e.get('evidence', [])) or 'Receipt pending'
        lines.append(f"| {e['title']} — {topics} | {e['status']}; {'trained weights' if e['trained_weights'] else 'no new weights'} | {branch} | {e['decision']} | {evidence}. {e['next']} |")
    lines += ['', '## Production versus experiments', '', data['production_note'], '',
              f"Local main snapshot: `{revision('main') or 'unavailable'}`. Branch snapshots do not establish remote publication; the publishing owner verifies that separately.", '',
              '## Update contract', '',
              'Edit `research-tracks.json` from execution receipts, then run `python -m evaluation.research_status`. Use stable experiment IDs across reruns; append an evidence link and explain revised decisions in LEARNINGS.md. The script checks the map and adds local Git snapshots; it does not inspect datasets, monitor jobs, train models, or turn plans into results. Historical coverage is selective, not a complete reassessment.', '']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('experiments/research-tracks.json'))
    p.add_argument('--out',type=Path,default=Path('experiments/STATUS.md'))
    args=p.parse_args()
    data=json.loads(args.source.read_text(encoding='utf-8-sig'))
    text=render(data)
    args.out.write_text(text,encoding='utf-8')
    print(f"Rendered {len(data['tracks'])} workstreams and {len(data['experiments'])} experiments to {args.out}")


if __name__=='__main__':
    main()
