"""Package neural policy/value rows into a self-contained Kaggle notebook (8C.1-8C.3).

Usage:
  python3 scripts/neural.py <input.jsonl> <output-dir>
      [--epochs N] [--hidden N] [--lr F] [--seed N] [--batch-size N]
      [--previous-weights <previous neural.pt>]

Input rows (JSONL):
  {"x": [number, ...], "actions": [[number, ...], ...],
   "visits": [number, ...], "value": 0..1, "battle": "<id>"}

`x` is a fixed-width feature vector, `actions` holds legal actions only
(variable count per row, fixed feature width), `visits` is the search-visit
target per action, and `value` is a win-probability target in [0, 1].

Writes `neural.ipynb` and `neural.meta.json` into <output-dir>. The notebook
trains a masked torch policy/value network (optionally continuing from
--previous-weights), exports ONNX under the contract
  inputs:  x[B,F], actions[B,N,A], mask[B,N] (float, 1 = legal)
  outputs: policy[B,N] probabilities, value[B,1]
and writes parity fixtures (`parity.json`) for scripts/neural-parity.ts.
Battle ids enter the notebook only as SHA-256 hashes, used for the grouped
train/evaluation split. No network access or credentials are involved.
"""
import argparse
import base64
import hashlib
import json
import math
import sys
import zlib
from pathlib import Path

NOTEBOOK_TEMPLATE = r'''import base64
import hashlib
import io
import json
import os
import random
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

payload = '__PAYLOAD__'
OUT_DIR = Path(os.environ.get('NEURAL_OUT_DIR', '/kaggle/working'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

data = json.loads(zlib.decompress(base64.b64decode(payload)))
rows = data['rows']
config = data['config']
eval_battles = set(data['evalBattles'])
canonical = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
train_sha256 = hashlib.sha256(canonical).hexdigest()
assert train_sha256 == data['trainSha256'], 'payload integrity check failed'

seed = int(config['seed'])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device', device)


class NeuralPolicyValue(nn.Module):
    # Masked policy/value net: forward(x, actions, mask) -> (policy, value).
    # policy is a masked softmax over legal actions; value is a sigmoid in [0, 1].
    def __init__(self, n_features, n_action_features, hidden=128):
        super().__init__()
        self.state = nn.Sequential(
            nn.Linear(n_features, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )
        self.action = nn.Sequential(
            nn.Linear(n_action_features, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )
        self.policy_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.value_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, x, actions, mask):
        state = self.state(x)
        action = self.action(actions)
        joined = torch.cat([state.unsqueeze(1).expand(-1, actions.shape[1], -1), action], dim=-1)
        logits = self.policy_head(joined).squeeze(-1)
        logits = logits + (mask - 1.0) * 10000.0
        policy = torch.softmax(logits, dim=1)
        value = torch.sigmoid(self.value_head(state))
        return policy, value


n_features = len(rows[0]['x'])
n_action_features = len(rows[0]['actions'][0])
hidden = int(config['hidden'])


def batch_tensors(batch_rows):
    batch = len(batch_rows)
    width = max(len(r['actions']) for r in batch_rows)
    x = np.zeros((batch, n_features), dtype=np.float32)
    actions = np.zeros((batch, width, n_action_features), dtype=np.float32)
    mask = np.zeros((batch, width), dtype=np.float32)
    policy_target = np.zeros((batch, width), dtype=np.float32)
    value_target = np.zeros((batch, 1), dtype=np.float32)
    for i, r in enumerate(batch_rows):
        x[i] = r['x']
        n = len(r['actions'])
        actions[i, :n] = r['actions']
        mask[i, :n] = 1.0
        visits = np.asarray(r['visits'], dtype=np.float64)
        policy_target[i, :n] = (visits / visits.sum()).astype(np.float32)
        value_target[i, 0] = r['value']
    def to(array):
        return torch.from_numpy(array).to(device)
    return to(x), to(actions), to(mask), to(policy_target), to(value_target)


train_rows = [r for r in rows if r['battleHash'] not in eval_battles]
eval_rows = [r for r in rows if r['battleHash'] in eval_battles]
assert train_rows, 'no train rows after battle split'

model = NeuralPolicyValue(n_features, n_action_features, hidden).to(device)
previous_sha256 = None
previous = data.get('previous')
if previous:
    raw = zlib.decompress(base64.b64decode(previous['payload']))
    assert hashlib.sha256(raw).hexdigest() == previous['sha256'], 'previous weights integrity check failed'
    checkpoint = torch.load(io.BytesIO(raw), map_location=device, weights_only=True)
    state_dict = checkpoint.get('state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    previous_sha256 = previous['sha256']
    print('loaded previous weights', previous_sha256)

optimizer = torch.optim.AdamW(model.parameters(), lr=float(config['lr']), weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(config['epochs'])))
batch_size = int(config['batchSize'])


def evaluate(data_rows):
    if not data_rows:
        return {}
    model.eval()
    policy_loss_total = 0.0
    value_brier_total = 0.0
    value_mae_total = 0.0
    top1_hits = 0
    count = 0
    with torch.no_grad():
        for start in range(0, len(data_rows), batch_size):
            batch = data_rows[start:start + batch_size]
            x, actions, mask, policy_target, value_target = batch_tensors(batch)
            policy, value = model(x, actions, mask)
            policy_loss_total += float((-(policy_target * torch.log(policy.clamp_min(1e-12))).sum(dim=1)).sum())
            value_brier_total += float(((value - value_target) ** 2).sum())
            value_mae_total += float((value - value_target).abs().sum())
            top1_hits += int((policy.argmax(dim=1) == policy_target.argmax(dim=1)).sum())
            count += len(batch)
    model.train()
    return {
        'policyLoss': policy_loss_total / count,
        'valueBrier': value_brier_total / count,
        'valueMae': value_mae_total / count,
        'top1': top1_hits / count,
        'rows': count,
    }


for epoch in range(int(config['epochs'])):
    model.train()
    order = np.random.default_rng(seed + epoch).permutation(len(train_rows))
    loss_total = 0.0
    policy_total = 0.0
    value_total = 0.0
    seen = 0
    for start in range(0, len(train_rows), batch_size):
        batch = [train_rows[int(i)] for i in order[start:start + batch_size]]
        x, actions, mask, policy_target, value_target = batch_tensors(batch)
        policy, value = model(x, actions, mask)
        policy_loss = -(policy_target * torch.log(policy.clamp_min(1e-12))).sum(dim=1).mean()
        value_loss = F.mse_loss(value, value_target)
        loss = policy_loss + value_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        weight = len(batch)
        loss_total += float(loss.detach()) * weight
        policy_total += float(policy_loss.detach()) * weight
        value_total += float(value_loss.detach()) * weight
        seen += weight
    scheduler.step()
    print('epoch', epoch + 1, 'loss', loss_total / seen, 'policy', policy_total / seen,
          'value', value_total / seen, 'eval', evaluate(eval_rows))

final_eval = evaluate(eval_rows)
model.eval()

onnx_path = OUT_DIR / 'neural.onnx'
onnx_exported = False
onnx_sha256 = None
if os.environ.get('NEURAL_SKIP_ONNX') == '1':
    print('skipping ONNX export (NEURAL_SKIP_ONNX=1)')
else:
    max_actions = max(len(r['actions']) for r in rows)
    dummy_x = torch.zeros(2, n_features)
    dummy_actions = torch.zeros(2, max_actions, n_action_features)
    dummy_mask = torch.ones(2, max_actions)
    if max_actions > 1:
        dummy_mask[1, -1] = 0.0
    model.to('cpu')
    with torch.no_grad():
        torch.onnx.export(model, (dummy_x, dummy_actions, dummy_mask), str(onnx_path),
                          input_names=['x', 'actions', 'mask'], output_names=['policy', 'value'],
                          dynamic_axes={'x': {0: 'B'}, 'actions': {0: 'B', 1: 'N'}, 'mask': {0: 'B', 1: 'N'},
                                        'policy': {0: 'B', 1: 'N'}, 'value': {0: 'B'}},
                          opset_version=17, dynamo=False)
    model.to(device)
    onnx_exported = True
    onnx_sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()

torch.save({
    'state_dict': model.state_dict(),
    'config': {'nFeatures': n_features, 'nActionFeatures': n_action_features, 'hidden': hidden},
    'trainSha256': train_sha256,
}, OUT_DIR / 'neural.pt')

parity_rows = rows[:64]
px, pactions, pmask, _, _ = batch_tensors(parity_rows)
with torch.no_grad():
    p_policy, p_value = model(px, pactions, pmask)
cases = []
for i, r in enumerate(parity_rows):
    n = len(r['actions'])
    cases.append({
        'x': r['x'],
        'actions': r['actions'],
        'policy': [float(v) for v in p_policy[i, :n].tolist()],
        'value': float(p_value[i, 0]),
    })
(OUT_DIR / 'parity.json').write_text(json.dumps({'version': 1, 'trainSha256': train_sha256, 'tolerance': 1e-5, 'cases': cases}))

if onnx_exported:
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
        feeds = {'x': px.cpu().numpy(), 'actions': pactions.cpu().numpy(), 'mask': pmask.cpu().numpy()}
        o_policy, o_value = session.run(['policy', 'value'], feeds)
        error = max(float(np.max(np.abs(o_policy - p_policy.cpu().numpy()))),
                    float(np.max(np.abs(o_value - p_value.cpu().numpy()))))
        print('onnx self-check max error', error)
        assert error < 1e-4, 'onnx self-check failed'
    except ImportError:
        print('onnxruntime unavailable in notebook env; scripts/neural-parity.ts will verify')

meta = {
    'version': 'neural-v1',
    'trainSha256': train_sha256,
    'previousSha256': previous_sha256,
    'device': str(device),
    'onnxExported': onnx_exported,
    'onnxSha256': onnx_sha256,
    'config': dict(config, nFeatures=n_features, nActionFeatures=n_action_features),
    'rows': len(rows),
    'trainRows': len(train_rows),
    'evalRows': len(eval_rows),
    'eval': final_eval,
}
(OUT_DIR / 'neural.json').write_text(json.dumps(meta, indent=2) + '\n')
print('DONE', device, 'onnx', onnx_exported, str(onnx_path), str(OUT_DIR / 'parity.json'))
'''


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_numbers(values, field, lineno):
    if not isinstance(values, list) or not values or not all(_is_number(v) for v in values):
        raise ValueError(f'row {lineno}: {field} must be a non-empty list of finite numbers')


def load_and_validate(path):
    """Return (raw_bytes, normalized_rows, raw_battles, dims)."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise ValueError(f'input not found: {path}') from None
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError as error:
        raise ValueError(f'invalid utf-8 in input: {error}') from None

    parsed = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            parsed.append((lineno, json.loads(line)))
        except json.JSONDecodeError as error:
            raise ValueError(f'row {lineno}: invalid JSON: {error}') from None
    if not parsed:
        raise ValueError('input has no rows (empty file)')

    normalized = []
    battles = []
    n_features = None
    n_action_features = None
    for lineno, row in parsed:
        if not isinstance(row, dict):
            raise ValueError(f'row {lineno}: expected a JSON object')
        for field in ('x', 'actions', 'visits', 'value', 'battle'):
            if field not in row:
                raise ValueError(f'row {lineno}: missing {field}')

        _check_numbers(row['x'], 'x', lineno)
        if n_features is None:
            n_features = len(row['x'])
        elif len(row['x']) != n_features:
            raise ValueError(f'row {lineno}: x feature length {len(row["x"])} != {n_features}')

        actions = row['actions']
        if not isinstance(actions, list) or not actions:
            raise ValueError(f'row {lineno}: actions must be a non-empty list of finite action vectors')
        for action in actions:
            _check_numbers(action, 'actions', lineno)
            if n_action_features is None:
                n_action_features = len(action)
            elif len(action) != n_action_features:
                raise ValueError(
                    f'row {lineno}: actions feature length {len(action)} != {n_action_features}'
                )

        visits = row['visits']
        if not isinstance(visits, list) or len(visits) != len(actions):
            raise ValueError(f'row {lineno}: visits length must equal actions length {len(actions)}')
        if not all(_is_number(v) for v in visits) or any(v < 0 for v in visits):
            raise ValueError(f'row {lineno}: visits must be finite numbers >= 0')
        if not sum(visits) > 0:
            raise ValueError(f'row {lineno}: visits must sum to a positive value')

        if not _is_number(row['value']) or not 0 <= row['value'] <= 1:
            raise ValueError(f'row {lineno}: value must be a finite number in [0, 1]')

        if not isinstance(row['battle'], str) or not row['battle']:
            raise ValueError(f'row {lineno}: battle must be a non-empty string')

        battles.append(row['battle'])
        normalized.append({
            'x': list(row['x']),
            'actions': [list(action) for action in actions],
            'visits': list(visits),
            'value': row['value'],
            'battleHash': hashlib.sha256(row['battle'].encode('utf-8')).hexdigest(),
        })

    dims = {
        'nFeatures': n_features,
        'nActionFeatures': n_action_features,
        'maxActions': max(len(r['actions']) for r in normalized),
    }
    return raw, normalized, battles, dims


def split_eval_battles(battles, seed):
    """Deterministic whole-battle eval split (about 10%, at least 1 and at most n-1)."""
    ordered = sorted(set(battles), key=lambda b: hashlib.sha256(f'{seed}:{b}'.encode('utf-8')).hexdigest())
    if len(ordered) < 2:
        return []
    n_eval = min(len(ordered) - 1, max(1, round(0.1 * len(ordered))))
    return ordered[:n_eval]


def main(argv=None):
    parser = argparse.ArgumentParser(description='Package neural training rows into a Kaggle notebook.')
    parser.add_argument('input', help='input .jsonl rows file')
    parser.add_argument('output_dir', help='directory for neural.ipynb and neural.meta.json')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--previous-weights', default=None,
                        help='previous neural.pt checkpoint to continue training from (8C.2/8C.3)')
    args = parser.parse_args(argv)

    if args.epochs < 1:
        parser.error('--epochs must be >= 1')
    if args.hidden < 4:
        parser.error('--hidden must be >= 4')
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('--lr must be a positive finite number')
    if args.seed < 0:
        parser.error('--seed must be >= 0')
    if args.batch_size < 1:
        parser.error('--batch-size must be >= 1')

    raw, rows, battles, dims = load_and_validate(Path(args.input))
    eval_battles = split_eval_battles(battles, args.seed)
    eval_hashes = {hashlib.sha256(b.encode('utf-8')).hexdigest() for b in eval_battles}
    train_rows = sum(1 for r in rows if r['battleHash'] not in eval_hashes)

    previous_entry = None
    previous_sha256 = None
    previous_bytes = 0
    if args.previous_weights is not None:
        previous_path = Path(args.previous_weights)
        if not previous_path.is_file():
            raise ValueError(f'previous weights not found: {previous_path}')
        previous_raw = previous_path.read_bytes()
        if not previous_raw:
            raise ValueError(f'previous weights file is empty: {previous_path}')
        previous_sha256 = hashlib.sha256(previous_raw).hexdigest()
        previous_bytes = len(previous_raw)
        previous_entry = {
            'sha256': previous_sha256,
            'payload': base64.b64encode(zlib.compress(previous_raw, 9)).decode('ascii'),
        }

    config = {
        'epochs': args.epochs,
        'hidden': args.hidden,
        'lr': args.lr,
        'seed': args.seed,
        'batchSize': args.batch_size,
    }
    canonical = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode('utf-8')
    train_sha256 = hashlib.sha256(canonical).hexdigest()

    payload_obj = {
        'rows': rows,
        'config': config,
        'evalBattles': [hashlib.sha256(b.encode('utf-8')).hexdigest() for b in eval_battles],
        'trainSha256': train_sha256,
        'previous': previous_entry,
    }
    payload_data = json.dumps(payload_obj, sort_keys=True, separators=(',', ':')).encode('utf-8')
    payload_b64 = base64.b64encode(zlib.compress(payload_data, 9)).decode('ascii')
    source = NOTEBOOK_TEMPLATE.replace('__PAYLOAD__', payload_b64)
    if '__PAYLOAD__' in source:
        raise ValueError('notebook template payload placeholder was not replaced')

    notebook = {
        'nbformat': 4,
        'nbformat_minor': 4,
        'metadata': {},
        'cells': [{
            'cell_type': 'code',
            'execution_count': None,
            'metadata': {},
            'outputs': [],
            'source': source.splitlines(True),
        }],
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'neural.ipynb').write_text(json.dumps(notebook), encoding='utf-8')

    meta = {
        'version': 'neural-v1',
        'rows': len(rows),
        'battles': len(set(battles)),
        'nFeatures': dims['nFeatures'],
        'nActionFeatures': dims['nActionFeatures'],
        'maxActions': dims['maxActions'],
        'inputSha256': hashlib.sha256(raw).hexdigest(),
        'trainSha256': train_sha256,
        'config': config,
        'previousSha256': previous_sha256,
        'previousBytes': previous_bytes,
        'split': {
            'battles': len(set(battles)),
            'evalBattles': len(eval_battles),
            'trainBattles': len(set(battles)) - len(eval_battles),
            'trainRows': train_rows,
            'evalRows': len(rows) - train_rows,
        },
    }
    (out_dir / 'neural.meta.json').write_text(
        json.dumps(meta, indent=2, sort_keys=True) + '\n', encoding='utf-8'
    )
    print(
        f"neural notebook rows={len(rows)} battles={len(set(battles))} "
        f"features={dims['nFeatures']} actionFeatures={dims['nActionFeatures']} "
        f"-> {out_dir / 'neural.ipynb'}"
    )


if __name__ == '__main__':
    sys.exit(main())
