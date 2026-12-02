"""Run two frozen CUDA pilot fits sequentially; keep raw outputs outside Git."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = Path('C:/code/minecraft/workspace/artifacts/reconstruction-fixtures/realistic-training-pilot-v2/training-data')
OUT = Path('C:/code/minecraft/unrenderer/runs/realistic-v2-pilot/20261201')
SNAPSHOT = ROOT / 'datasets/realistic-v2/train.json'
EXPECTED = 'ca1c40ed89e16e62e0188166912d49d62f04394f91f4d740a167d6517af3753e'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert sha(SNAPSHOT) == EXPECTED
    assert torch.cuda.is_available(), 'CUDA required for this authorized pilot'
    free, total = torch.cuda.mem_get_info()
    # Native prepared data is approximately 5.1 GB, plus model/activations.
    resident = free >= 9 * 1024**3
    OUT.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src') + os.pathsep + str(ROOT),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    receipt = dict(seed=17, epochs=10, frames=288, optimizer_steps_per_fit=2880,
                   base_code_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                   code_sha256={name: sha(ROOT / name) for name in
                                ('training/train.py', 'training/dataset.py', 'src/unrenderer/model.py', 'src/unrenderer/native.py')},
                   optimizer='Adam', learning_rate=.003,
                   device='cuda', gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                   free_vram_at_start=free, total_vram=total, train_sha256=EXPECTED,
                   validation_sha256=sha(ROOT / 'datasets/realistic-v2/validation.json'),
                   wrapper_sha256=sha(Path(__file__)), arms=[],
                   timing_scope='Subprocess wall time includes data verification and preparation; not GPU kernel-active time.')
    for name, native in [('same-reader', False), ('native-detail', True)]:
        output = OUT / name / 'reader.pt'
        command = [sys.executable, '-m', 'training.train', '--root', str(DATA), '--snapshot', str(SNAPSHOT),
                   '--out', str(output), '--epochs', '10', '--seed', '17', '--device', 'cuda',
                   '--track', '--loss-report-interval', '2']
        if native:
            command.append('--native-ownership')
        if resident or not native:
            command.append('--device-resident')
        print(json.dumps(dict(event='starting', arm=name, command=command)), flush=True)
        started = time.perf_counter()
        with (OUT / (name + '.log')).open('x', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        row = dict(name=name, command=command, exit_code=result.returncode,
                   subprocess_seconds=time.perf_counter() - started)
        if output.exists():
            row['checkpoint_sha256'] = sha(output)
        receipt['arms'].append(row)
        (OUT / 'training-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(row), flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
