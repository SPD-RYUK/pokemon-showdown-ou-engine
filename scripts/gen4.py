"""Package Gen4 neural policy/value rows into a CUDA-enforced Kaggle notebook.

Usage:
  python3 scripts/gen4.py <input.jsonl> <output-dir>
      [--epochs N] [--hidden N] [--lr F] [--seed N] [--batch-size N]
      [--weight-decay F] [--value-target-shrink F]
      [--eval-fraction F] [--calibration-fraction F]
  python3 scripts/gen4.py --pack <model-dir> [--pack-out <gen4.zip>]

Gen4 reuses scripts/neural.py for row validation (`load_and_validate`), battle
hashing, and the exact ONNX / parity / meta contract
  inputs:  x[B,46], actions[B,N,14], mask[B,N] (float, 1 = legal)
  outputs: policy[B,N] probabilities, value[B,1]
and enforces the 46/14 feature widths neural.py only checks for consistency.

Differences from neural.py, aimed at value calibration (Gen3 held-out value
Brier 0.276 was worse than predicting 0.5, which scores 0.25):

- Three-way whole-battle split (train / calibration / held-out) by the same
  seeded battle-hash order neural.py uses for its eval split.
- Encoded-state decontamination: a row's state hash covers canonical
  (x, actions). Calibration/held-out rows whose encoded state also occurs in
  an earlier split are dropped (counts recorded in gen4.meta.json), so no
  repeated encoded state crosses splits; the notebook re-asserts disjoint
  state sets among train, calibration and held-out rows.
- Whole-battle weighting in training: each train row weighs
  1 / rows-in-its-battle (normalized to mean 1), so long battles cannot
  dominate policy/value losses.
- Regularization: AdamW weight_decay from --weight-decay (default 0.01,
  100x neural.py) and value targets shrunk toward 0.5 during training.
- Post-hoc value shrinkage: after training, a grid of shrink factors
  alpha in [0, 1] is scored by battle-weighted Brier on the calibration
  battles only; the winner is baked into the exported model as
  0.5 + alpha * (value - 0.5), so ONNX, parity fixtures and held-out
  predictions all carry the calibrated value.
- The notebook requires CUDA (asserts `torch.cuda.is_available()`), exports
  ONNX unconditionally, writes heldout-predictions.jsonl and
  heldout-metrics.json (final vs raw vs the 0.5 baseline), and packs
  neural.pt, neural.onnx, parity.json, neural.json,
  heldout-predictions.jsonl and heldout-metrics.json into gen4.zip.
  `--pack` rebuilds that zip locally from the six artifacts without training.

This generator never trains; generation writes only gen4.ipynb and
gen4.meta.json into the output directory.
"""
import argparse
import base64
import hashlib
import json
import math
import sys
import zlib
from pathlib import Path
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neural import load_and_validate

EXPECTED_FEATURES = 46
EXPECTED_ACTION_FEATURES = 14

PACK_MEMBERS = [
    'neural.pt',
    'neural.onnx',
    'parity.json',
    'neural.json',
    'heldout-predictions.jsonl',
    'heldout-metrics.json',
]

NOTEBOOK_TEMPLATE = r'''import base64
import hashlib
import io
import json
import os
import random
import zipfile
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

payload = '__PAYLOAD__'
OUT_DIR = Path(os.environ.get('NEURAL_OUT_DIR', '/kaggle/working'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

data = json.loads(zlib.decompress(base64.b64decode(payload)))
rows = data['rows']
config = data['config']
eval_battles = set(data['evalBattles'])
calibration_battles = set(data['calibrationBattles'])
canonical = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
train_sha256 = hashlib.sha256(canonical).hexdigest()
assert train_sha256 == data['trainSha256'], 'payload integrity check failed'

seed = int(config['seed'])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
assert torch.cuda.is_available(), 'Gen4 notebook requires a CUDA GPU (Kaggle GPU); refusing to train on CPU'
torch.cuda.manual_seed_all(seed)
device = torch.device('cuda')
print('device', device)

value_target_shrink = float(config['valueTargetShrink'])


class NeuralPolicyValue(nn.Module):
    # Masked policy/value net (identical to scripts/neural.py):
    # forward(x, actions, mask) -> (policy, value), value a sigmoid in [0, 1].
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


class Gen4ShrunkValue(nn.Module):
    # Export wrapper baking calibration shrinkage toward 0.5 into the model:
    # value' = 0.5 + self.value_shrink * (value - 0.5). Policy is unchanged.
    def __init__(self, base, value_shrink):
        super().__init__()
        self.base = base
        self.value_shrink = float(value_shrink)

    def forward(self, x, actions, mask):
        policy, value = self.base(x, actions, mask)
        return policy, 0.5 + self.value_shrink * (value - 0.5)


n_features = len(rows[0]['x'])
n_action_features = len(rows[0]['actions'][0])
hidden = int(config['hidden'])

train_rows = [r for r in rows if r['battleHash'] not in eval_battles and r['battleHash'] not in calibration_battles]
calibration_rows = [r for r in rows if r['battleHash'] in calibration_battles]
eval_rows = [r for r in rows if r['battleHash'] in eval_battles]
assert train_rows, 'no train rows after battle split'
assert calibration_rows, 'no calibration rows after battle split'
assert eval_rows, 'no held-out rows after battle split'

train_states = {r['stateHash'] for r in train_rows}
calibration_states = {r['stateHash'] for r in calibration_rows}
eval_states = {r['stateHash'] for r in eval_rows}
assert not (train_states & calibration_states), 'encoded state crosses train/calibration split'
assert not (train_states & eval_states), 'encoded state crosses train/eval split'
assert not (calibration_states & eval_states), 'encoded state crosses calibration/eval split'

# Whole-battle weights: each train battle contributes equal total weight.
battle_counts = {}
for r in train_rows:
    battle_counts[r['battleHash']] = battle_counts.get(r['battleHash'], 0) + 1
battle_weight_by_hash = {
    h: len(train_rows) / (len(battle_counts) * c) for h, c in battle_counts.items()
}


def batch_tensors(batch_rows):
    batch = len(batch_rows)
    width = max(len(r['actions']) for r in batch_rows)
    x = np.zeros((batch, n_features), dtype=np.float32)
    actions = np.zeros((batch, width, n_action_features), dtype=np.float32)
    mask = np.zeros((batch, width), dtype=np.float32)
    policy_target = np.zeros((batch, width), dtype=np.float32)
    value_target = np.zeros((batch, 1), dtype=np.float32)
    raw_value_target = np.zeros((batch, 1), dtype=np.float32)
    battle_weight = np.ones((batch,), dtype=np.float32)
    for i, r in enumerate(batch_rows):
        x[i] = r['x']
        n = len(r['actions'])
        actions[i, :n] = r['actions']
        mask[i, :n] = 1.0
        visits = np.asarray(r['visits'], dtype=np.float64)
        policy_target[i, :n] = (visits / visits.sum()).astype(np.float32)
        raw_value = float(r['value'])
        value_target[i, 0] = 0.5 + value_target_shrink * (raw_value - 0.5)
        raw_value_target[i, 0] = raw_value
        battle_weight[i] = battle_weight_by_hash.get(r['battleHash'], 1.0)
    def to(array):
        return torch.from_numpy(array).to(device)
    return to(x), to(actions), to(mask), to(policy_target), to(value_target), to(battle_weight), to(raw_value_target)


model = NeuralPolicyValue(n_features, n_action_features, hidden).to(device)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=float(config['lr']), weight_decay=float(config['weightDecay'])
)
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
            x, actions, mask, policy_target, _shrunk_target, _bw, raw_target = batch_tensors(batch)
            policy, value = model(x, actions, mask)
            policy_loss_total += float((-(policy_target * torch.log(policy.clamp_min(1e-12))).sum(dim=1)).sum())
            value_brier_total += float(((value - raw_target) ** 2).sum())
            value_mae_total += float((value - raw_target).abs().sum())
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


def predict_values(data_rows, net):
    net.eval()
    values = []
    with torch.no_grad():
        for start in range(0, len(data_rows), batch_size):
            batch = data_rows[start:start + batch_size]
            x, actions, mask, _pt, _vt, _bw, _raw = batch_tensors(batch)
            _policy, value = net(x, actions, mask)
            values.extend(float(v) for v in value.cpu().numpy().reshape(-1))
    net.train()
    return np.asarray(values, dtype=np.float64)


def battle_weights_for(data_rows):
    counts = {}
    for r in data_rows:
        counts[r['battleHash']] = counts.get(r['battleHash'], 0) + 1
    weights = np.asarray([1.0 / counts[r['battleHash']] for r in data_rows], dtype=np.float64)
    return weights / weights.sum()


def battle_weighted_brier(preds, targets, data_rows):
    w = battle_weights_for(data_rows)
    return float((w * (np.asarray(preds) - np.asarray(targets)) ** 2).sum())


def value_metrics(preds, targets, data_rows):
    preds = np.clip(np.asarray(preds, dtype=np.float64), 0.0, 1.0)
    targets = np.asarray(targets, dtype=np.float64)
    w = battle_weights_for(data_rows)
    clipped = np.clip(preds, 1e-7, 1.0 - 1e-7)
    return {
        'brier': float(np.mean((preds - targets) ** 2)),
        'mae': float(np.mean(np.abs(preds - targets))),
        'logLoss': float(-np.mean(targets * np.log(clipped) + (1.0 - targets) * np.log(1.0 - clipped))),
        'battleWeightedBrier': battle_weighted_brier(preds, targets, data_rows),
        'battleWeightedMae': float((w * np.abs(preds - targets)).sum()),
        'rows': int(len(data_rows)),
        'battles': int(len({r['battleHash'] for r in data_rows})),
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
        x, actions, mask, policy_target, value_target, battle_weight, _raw_target = batch_tensors(batch)
        policy, value = model(x, actions, mask)
        weight_sum = battle_weight.sum()
        policy_per_row = -(policy_target * torch.log(policy.clamp_min(1e-12))).sum(dim=1)
        policy_loss = (policy_per_row * battle_weight).sum() / weight_sum
        value_per_row = ((value - value_target) ** 2).sum(dim=1)
        value_loss = (value_per_row * battle_weight).sum() / weight_sum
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

# Calibration: choose output shrinkage on calibration battles only (never held-out).
base_model = model
calibration_raw = predict_values(calibration_rows, base_model)
calibration_targets = np.asarray([float(r['value']) for r in calibration_rows], dtype=np.float64)
best_alpha = 1.0
best_brier = float('inf')
for alpha in [i / 20.0 for i in range(21)]:
    shrunk = 0.5 + alpha * (calibration_raw - 0.5)
    brier = battle_weighted_brier(shrunk, calibration_targets, calibration_rows)
    if brier < best_brier - 1e-12:
        best_brier = brier
        best_alpha = alpha
value_shrink = float(best_alpha)
print('calibration value_shrink', value_shrink, 'battle-weighted Brier', best_brier)
model = Gen4ShrunkValue(base_model, value_shrink)

final_eval = evaluate(eval_rows)
model.eval()

onnx_path = OUT_DIR / 'neural.onnx'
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
assert onnx_path.is_file(), 'ONNX export did not produce neural.onnx'
onnx_sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()

torch.save({
    'state_dict': base_model.state_dict(),
    'config': {'nFeatures': n_features, 'nActionFeatures': n_action_features, 'hidden': hidden},
    'gen4': {
        'valueShrink': value_shrink,
        'valueTargetShrink': value_target_shrink,
        'weightDecay': float(config['weightDecay']),
        'wholeBattleWeighting': True,
    },
    'trainSha256': train_sha256,
}, OUT_DIR / 'neural.pt')

parity_rows = rows[:64]
px, pactions, pmask, _pt, _vt, _bw, _raw = batch_tensors(parity_rows)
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

# Held-out predictions and metrics vs the 0.5 baseline (shrunk final model).
heldout_targets = np.asarray([float(r['value']) for r in eval_rows], dtype=np.float64)
heldout_raw = predict_values(eval_rows, base_model)
heldout_final = predict_values(eval_rows, model)
baseline_preds = np.full(len(eval_rows), 0.5, dtype=np.float64)
final_metrics = value_metrics(heldout_final, heldout_targets, eval_rows)
raw_metrics = value_metrics(heldout_raw, heldout_targets, eval_rows)
baseline05 = value_metrics(baseline_preds, heldout_targets, eval_rows)
heldout_metrics = {
    'rows': len(eval_rows),
    'battles': int(len({r['battleHash'] for r in eval_rows})),
    'valueShrink': value_shrink,
    'calibration': {
        'rows': len(calibration_rows),
        'battles': int(len({r['battleHash'] for r in calibration_rows})),
        'alpha': value_shrink,
        'brierRaw': float(np.mean((calibration_raw - calibration_targets) ** 2)),
        'brierShrunk': float(np.mean((0.5 + value_shrink * (calibration_raw - 0.5) - calibration_targets) ** 2)),
        'battleWeightedBrierRaw': battle_weighted_brier(calibration_raw, calibration_targets, calibration_rows),
        'battleWeightedBrierShrunk': best_brier,
    },
    'final': final_metrics,
    'raw': raw_metrics,
    'baseline05': baseline05,
    'finalBeatsBaselineBrier': bool(final_metrics['brier'] < baseline05['brier']),
    'finalBeatsRawBrier': bool(final_metrics['brier'] < raw_metrics['brier']),
}
(OUT_DIR / 'heldout-metrics.json').write_text(json.dumps(heldout_metrics, indent=2) + '\n')
with open(OUT_DIR / 'heldout-predictions.jsonl', 'w', encoding='utf-8') as fh:
    for i, r in enumerate(eval_rows):
        fh.write(json.dumps({
            'battleHash': r['battleHash'],
            'stateHash': r['stateHash'],
            'value': float(r['value']),
            'prediction': float(heldout_final[i]),
            'predictionRaw': float(heldout_raw[i]),
        }) + '\n')

meta = {
    'version': 'neural-v1',
    'generator': 'gen4',
    'trainSha256': train_sha256,
    'device': str(device),
    'onnxExported': True,
    'onnxSha256': onnx_sha256,
    'config': dict(config, nFeatures=n_features, nActionFeatures=n_action_features),
    'gen4': {
        'valueShrink': value_shrink,
        'valueTargetShrink': value_target_shrink,
        'weightDecay': float(config['weightDecay']),
        'wholeBattleWeighting': True,
    },
    'rows': len(rows),
    'trainRows': len(train_rows),
    'calibrationRows': len(calibration_rows),
    'evalRows': len(eval_rows),
    'eval': final_eval,
    'heldout': heldout_metrics,
}
(OUT_DIR / 'neural.json').write_text(json.dumps(meta, indent=2) + '\n')

zip_path = OUT_DIR / 'gen4.zip'
members = ['neural.pt', 'neural.onnx', 'parity.json', 'neural.json', 'heldout-predictions.jsonl', 'heldout-metrics.json']
for member in members:
    assert (OUT_DIR / member).is_file(), f'missing artifact for gen4.zip: {member}'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as archive:
    for member in members:
        archive.write(OUT_DIR / member, member)
print('DONE', device, 'gen4.zip', str(zip_path), 'valueShrink', value_shrink,
      'heldoutBrier', final_metrics['brier'], 'baseline05Brier', baseline05['brier'])
'''


def _state_hash(row):
    canonical = json.dumps([row['x'], row['actions']], sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(canonical).hexdigest()


def three_way_split(battles, seed, eval_fraction, calibration_fraction):
    """Deterministic whole-battle train/calibration/eval split (seeded hash order)."""
    ordered = sorted(
        set(battles),
        key=lambda b: hashlib.sha256(f'{seed}:{b}'.encode('utf-8')).hexdigest(),
    )
    if len(ordered) < 3:
        raise ValueError(f'need at least 3 battles for train/calibration/held-out splits, got {len(ordered)}')
    n_eval = min(len(ordered) - 2, max(1, round(eval_fraction * len(ordered))))
    n_calibration = min(
        len(ordered) - 1 - n_eval,
        max(1, round(calibration_fraction * len(ordered))),
    )
    eval_battles = ordered[:n_eval]
    calibration_battles = ordered[n_eval:n_eval + n_calibration]
    return eval_battles, calibration_battles


def decontaminate(rows, eval_hashes, calibration_hashes):
    """Drop calibration/held-out rows whose encoded state occurs in an earlier split.

    Train rows are always kept. Calibration rows colliding with train states
    are dropped; held-out rows colliding with kept train or calibration
    states are dropped. Splits are identified by battleHash (the only battle
    identifier load_and_validate keeps). Returns (kept_rows, counts).
    """
    eval_set = set(eval_hashes)
    calibration_set = set(calibration_hashes)
    train_states = {
        row['stateHash']
        for row in rows
        if row['battleHash'] not in eval_set and row['battleHash'] not in calibration_set
    }
    calibration_states = {
        row['stateHash']
        for row in rows
        if row['battleHash'] in calibration_set and row['stateHash'] not in train_states
    }
    kept = []
    dropped_calibration = 0
    dropped_eval = 0
    for row in rows:
        if row['battleHash'] in calibration_set:
            if row['stateHash'] in train_states:
                dropped_calibration += 1
                continue
            kept.append(row)
        elif row['battleHash'] in eval_set:
            if row['stateHash'] in train_states or row['stateHash'] in calibration_states:
                dropped_eval += 1
                continue
            kept.append(row)
        else:
            kept.append(row)
    if not any(row['battleHash'] in calibration_set for row in kept):
        raise ValueError('state decontamination emptied the calibration split')
    if not any(row['battleHash'] in eval_set for row in kept):
        raise ValueError('state decontamination emptied the held-out split')
    return kept, {
        'droppedCalibrationRows': dropped_calibration,
        'droppedEvalRows': dropped_eval,
        'droppedRows': dropped_calibration + dropped_eval,
    }


def pack(model_dir, pack_out=None):
    """Zip the six Gen4 artifacts from <model-dir> into gen4.zip (no training)."""
    model_dir = Path(model_dir)
    missing = [member for member in PACK_MEMBERS if not (model_dir / member).is_file()]
    if missing:
        raise ValueError(
            f'missing required artifacts in {model_dir}: {", ".join(missing)}'
        )
    out = Path(pack_out) if pack_out else model_dir / 'gen4.zip'
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as archive:
        for member in PACK_MEMBERS:
            archive.write(model_dir / member, member)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f'gen4 pack {out} sha256={digest} members={len(PACK_MEMBERS)}')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description='Package Gen4 rows into a CUDA-enforced Kaggle notebook.')
    parser.add_argument('input', nargs='?', help='input .jsonl rows file')
    parser.add_argument('output_dir', nargs='?', help='directory for gen4.ipynb and gen4.meta.json')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--value-target-shrink', type=float, default=0.9)
    parser.add_argument('--eval-fraction', type=float, default=0.15)
    parser.add_argument('--calibration-fraction', type=float, default=0.15)
    parser.add_argument('--pack', default=None, help='model directory to zip into gen4.zip (no training)')
    parser.add_argument('--pack-out', default=None, help='zip path for --pack (default <model-dir>/gen4.zip)')
    args = parser.parse_args(argv)

    if args.pack is not None:
        if args.input is not None or args.output_dir is not None:
            parser.error('--pack takes a model directory only; do not pass input/output_dir')
        pack(args.pack, args.pack_out)
        return 0

    if args.input is None or args.output_dir is None:
        parser.error('input and output_dir are required unless --pack is given')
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
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error('--weight-decay must be a finite number >= 0')
    if not math.isfinite(args.value_target_shrink) or not 0 <= args.value_target_shrink <= 1:
        parser.error('--value-target-shrink must be in [0, 1]')
    if not math.isfinite(args.eval_fraction) or not 0 < args.eval_fraction < 1:
        parser.error('--eval-fraction must be in (0, 1)')
    if not math.isfinite(args.calibration_fraction) or not 0 < args.calibration_fraction < 1:
        parser.error('--calibration-fraction must be in (0, 1)')
    if args.eval_fraction + args.calibration_fraction >= 1:
        parser.error('--eval-fraction + --calibration-fraction must be < 1')

    raw, rows, battles, dims = load_and_validate(Path(args.input))
    if dims['nFeatures'] != EXPECTED_FEATURES:
        raise ValueError(
            f"expected {EXPECTED_FEATURES} x features for the Gen4 46/14 ONNX contract, "
            f"got {dims['nFeatures']}"
        )
    if dims['nActionFeatures'] != EXPECTED_ACTION_FEATURES:
        raise ValueError(
            f"expected {EXPECTED_ACTION_FEATURES} action features for the Gen4 46/14 ONNX contract, "
            f"got {dims['nActionFeatures']}"
        )

    for row in rows:
        row['stateHash'] = _state_hash(row)

    eval_battles, calibration_battles = three_way_split(
        battles, args.seed, args.eval_fraction, args.calibration_fraction
    )
    eval_hashes_early = {hashlib.sha256(b.encode('utf-8')).hexdigest() for b in eval_battles}
    calibration_hashes_early = {hashlib.sha256(b.encode('utf-8')).hexdigest() for b in calibration_battles}
    kept_rows, drop_counts = decontaminate(rows, eval_hashes_early, calibration_hashes_early)

    config = {
        'epochs': args.epochs,
        'hidden': args.hidden,
        'lr': args.lr,
        'seed': args.seed,
        'batchSize': args.batch_size,
        'weightDecay': args.weight_decay,
        'valueTargetShrink': args.value_target_shrink,
    }
    payload_rows = [
        {
            'x': row['x'],
            'actions': row['actions'],
            'visits': row['visits'],
            'value': row['value'],
            'battleHash': row['battleHash'],
            'stateHash': row['stateHash'],
        }
        for row in kept_rows
    ]
    canonical = json.dumps(payload_rows, sort_keys=True, separators=(',', ':')).encode('utf-8')
    train_sha256 = hashlib.sha256(canonical).hexdigest()

    eval_hashes = [hashlib.sha256(b.encode('utf-8')).hexdigest() for b in eval_battles]
    calibration_hashes = [hashlib.sha256(b.encode('utf-8')).hexdigest() for b in calibration_battles]
    payload_obj = {
        'rows': payload_rows,
        'config': config,
        'evalBattles': eval_hashes,
        'calibrationBattles': calibration_hashes,
        'trainSha256': train_sha256,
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

    eval_set = set(eval_hashes)
    calibration_set = set(calibration_hashes)
    train_rows = sum(
        1 for row in kept_rows if row['battleHash'] not in eval_set and row['battleHash'] not in calibration_set
    )
    calibration_rows = sum(1 for row in kept_rows if row['battleHash'] in calibration_set)
    eval_rows = sum(1 for row in kept_rows if row['battleHash'] in eval_set)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'gen4.ipynb').write_text(json.dumps(notebook), encoding='utf-8')

    meta = {
        'version': 'gen4-v1',
        'generator': 'gen4',
        'rows': len(payload_rows),
        'inputRows': len(rows),
        'battles': len(set(battles)),
        'nFeatures': dims['nFeatures'],
        'nActionFeatures': dims['nActionFeatures'],
        'maxActions': dims['maxActions'],
        'inputSha256': hashlib.sha256(raw).hexdigest(),
        'trainSha256': train_sha256,
        'config': dict(config, evalFraction=args.eval_fraction, calibrationFraction=args.calibration_fraction),
        'split': {
            'battles': len(set(battles)),
            'trainBattles': len(set(battles)) - len(eval_battles) - len(calibration_battles),
            'calibrationBattles': len(calibration_battles),
            'evalBattles': len(eval_battles),
            'trainRows': train_rows,
            'calibrationRows': calibration_rows,
            'evalRows': eval_rows,
            'droppedCalibrationRows': drop_counts['droppedCalibrationRows'],
            'droppedEvalRows': drop_counts['droppedEvalRows'],
            'droppedRows': drop_counts['droppedRows'],
        },
    }
    (out_dir / 'gen4.meta.json').write_text(
        json.dumps(meta, indent=2, sort_keys=True) + '\n', encoding='utf-8'
    )
    print(
        f"gen4 notebook rows={len(payload_rows)}/{len(rows)} battles={len(set(battles))} "
        f"features={dims['nFeatures']} actionFeatures={dims['nActionFeatures']} "
        f"dropped={drop_counts['droppedRows']} -> {out_dir / 'gen4.ipynb'}"
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
