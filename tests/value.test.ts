import { createHash } from 'node:crypto';
import { describe, expect, it } from 'vitest';
import type { ReplayRecord } from '../src/data/replay-archive.js';
import {
  HEURISTIC_TEMPERATURE,
  VALUE_FEATURE_NAMES,
  extractValueRows,
  extractValues,
  heuristicProbability,
  parseOutcome,
} from '../src/data/value.js';

const sha256 = (s: string) => createHash('sha256').update(s).digest('hex');

const HEADER = [
  '|t:|1',
  '|gametype|singles',
  '|player|p1|Alice|alice|1500',
  '|player|p2|Bob|bob|1500',
  '|gen|9',
  '|tier|[Gen 9] OU',
  '|clearpoke',
  '|poke|p1|Pikachu, M|',
  '|poke|p1|Mew|',
  '|poke|p2|Dragonite, M|',
  '|poke|p2|Blissey, F|',
  '|teampreview',
  '|teamsize|p1|2',
  '|teamsize|p2|2',
  '|start',
  '|switch|p1a: Sparky|Pikachu, M|100/100',
  '|switch|p2a: Lance|Dragonite, M|100/100',
].join('\n');

const log = (...turns: string[][]) =>
  [HEADER, ...turns.map((lines) => lines.join('\n'))].join('\n');

const BASIC_TURNS: string[][] = [
  [
    '|turn|1',
    '|move|p1a: Sparky|Thunder Wave|p2a: Lance',
    '|-status|p2a: Lance|par',
    '|move|p2a: Lance|Outrage|p1a: Sparky',
    '|-damage|p1a: Sparky|80/100',
  ],
  [
    '|turn|2',
    '|switch|p1a: Mew|Mew|100/100',
    '|move|p2a: Lance|Outrage|p1a: Mew',
    '|move|p1a: Mew|Pound|p2a: Lance',
  ],
];

const BASIC_P1_WIN = [...BASIC_TURNS, ['|win|Alice']];
const BASIC_P2_WIN = [...BASIC_TURNS, ['|win|Bob']];

const opts = { battleHash: 'a'.repeat(64) };
const rowsOf = (text: string, o = opts) => extractValueRows(text, o);
const rowAt = (rows: ReturnType<typeof extractValueRows>['rows'], turn: number, side: string) =>
  rows.find((r) => r.turn === turn && r.side === side)!;
const feat = (row: { x: number[] }, name: string) => row.x[VALUE_FEATURE_NAMES.indexOf(name)]!;

describe('outcome labels', () => {
  it('decisive p1 win: p1 rows y=1 and p2 rows y=0 at every turn, both perspectives emitted', () => {
    const { rows, counts, outcome } = rowsOf(log(...BASIC_P1_WIN));
    expect(outcome).toBe('p1');
    expect(rows).toHaveLength(4);
    for (const r of rows) {
      expect(r.y).toBe(r.side === 'p1' ? 1 : 0);
    }
    expect(counts.rows).toBe(4);
    expect(counts.turns).toBe(2);
  });

  it('decisive p2 win flips labels', () => {
    const { rows, outcome } = rowsOf(log(...BASIC_P2_WIN));
    expect(outcome).toBe('p2');
    expect(rowAt(rows, 1, 'p1').y).toBe(0);
    expect(rowAt(rows, 1, 'p2').y).toBe(1);
  });

  it('tie labels both perspectives 0.5', () => {
    const { rows, counts, outcome } = rowsOf(log(...BASIC_TURNS, ['|tie|']));
    expect(outcome).toBe('tie');
    expect(rows.length).toBeGreaterThan(0);
    expect(rows.every((r) => r.y === 0.5)).toBe(true);
    expect(counts.tieBattles).toBe(1);
  });

  it('unclear outcomes are skipped whole-battle with a count: no win line', () => {
    const { rows, counts, outcome } = rowsOf(log(...BASIC_TURNS));
    expect(outcome).toBe('unclear');
    expect(rows).toHaveLength(0);
    expect(counts.skippedUnclearOutcomeBattles).toBe(1);
  });

  it('unclear: multiple distinct winners, win+tie together, and unknown winner name', () => {
    expect(parseOutcome(log(...BASIC_TURNS, ['|win|Alice', '|win|Bob']))).toBe('unclear');
    expect(parseOutcome(log(...BASIC_TURNS, ['|win|Alice', '|tie|']))).toBe('unclear');
    expect(parseOutcome(log(...BASIC_TURNS, ['|win|Mallory']))).toBe('unclear');
    // repeated identical win line is still one decisive outcome
    expect(parseOutcome(log(...BASIC_TURNS, ['|win|Alice', '|win|Alice']))).toBe('p1');
  });
});

describe('features', () => {
  it('fixed-length finite numeric features covering HP, remaining counts, status, hazards and boosts', () => {
    const { rows } = rowsOf(log(...BASIC_P1_WIN));
    for (const r of rows) {
      expect(r.x).toHaveLength(VALUE_FEATURE_NAMES.length);
      expect(r.x.every((v) => Number.isFinite(v))).toBe(true);
    }
    const joined = VALUE_FEATURE_NAMES.join(' ');
    for (const topic of ['hp', 'alive', 'status', 'hazard', 'boost']) {
      expect(joined).toContain(topic);
    }
  });

  it('row shape is exactly {battleHash, turn, side, x, y, heuristic}', () => {
    const { rows } = rowsOf(log(...BASIC_P1_WIN));
    expect(Object.keys(rowAt(rows, 1, 'p1'))).toEqual([
      'battleHash',
      'turn',
      'side',
      'x',
      'y',
      'heuristic',
    ]);
  });

  it('turn-1 preturn features see no revealed moves yet (no same-turn leak)', () => {
    const oneSided = log(
      [
        '|turn|1',
        '|move|p1a: Sparky|Thunder Wave|p2a: Lance',
        '|cant|p2a: Lance|flinch',
      ],
      [
        '|turn|2',
        '|move|p1a: Sparky|Thunder Wave|p2a: Lance',
        '|move|p2a: Lance|Outrage|p1a: Sparky',
        '|win|Alice',
      ],
    );
    const { rows } = rowsOf(oneSided);
    expect(feat(rowAt(rows, 1, 'p1'), 'active_revealed_moves_diff')).toBe(0);
    // Pikachu revealed Thunder Wave on turn 1 and Lance revealed nothing,
    // so by turn 2 p1 leads by one revealed move (1/4).
    expect(feat(rowAt(rows, 2, 'p1'), 'active_revealed_moves_diff')).toBeCloseTo(0.25, 10);
    expect(feat(rowAt(rows, 2, 'p2'), 'active_revealed_moves_diff')).toBeCloseTo(-0.25, 10);
  });

  it('preview aliases are deduped: nicknamed leads do not inflate roster/alive counts', () => {
    const { rows } = rowsOf(log(...BASIC_P1_WIN));
    // 2v2 at full HP: alive_mean = 2/6, team_hp_mean = 200/600, regardless of |poke| phantoms
    expect(feat(rowAt(rows, 1, 'p1'), 'alive_mean')).toBeCloseTo(2 / 6, 10);
    expect(feat(rowAt(rows, 1, 'p1'), 'team_hp_mean')).toBeCloseTo(200 / 600, 10);
    expect(feat(rowAt(rows, 1, 'p1'), 'alive_diff')).toBe(0);
  });
});

describe('preview alias dedupe (forme reveals)', () => {
  it('Dudunsparce preview alias (Dudunsparce-* -> Dudunsparce-Three-Segment) does not inflate the roster', () => {
    const formeLog = [
      '|t:|1',
      '|gametype|singles',
      '|player|p1|Alice|alice|1500',
      '|player|p2|Bob|bob|1500',
      '|gen|9',
      '|tier|[Gen 9] OU',
      '|clearpoke',
      '|poke|p1|Dudunsparce-*, M|',
      '|poke|p1|Mew|',
      '|poke|p2|Dragonite, M|',
      '|poke|p2|Blissey, F|',
      '|teampreview',
      '|teamsize|p1|2',
      '|teamsize|p2|2',
      '|start',
      '|switch|p1a: Dudunsparce|Dudunsparce-Three-Segment, M|100/100',
      '|switch|p2a: Lance|Dragonite, M|100/100',
      '|turn|1',
      '|move|p1a: Dudunsparce|Earthquake|p2a: Lance',
      '|move|p2a: Lance|Outrage|p1a: Dudunsparce',
      '|win|Alice',
    ].join('\n');
    const { rows } = rowsOf(formeLog);
    const t1 = rowAt(rows, 1, 'p1');
    expect(feat(t1, 'alive_mean')).toBeCloseTo(2 / 6, 10);
    expect(feat(t1, 'team_hp_mean')).toBeCloseTo(200 / 600, 10);
    expect(feat(t1, 'alive_diff')).toBe(0);
    expect(t1.heuristic).toBeCloseTo(0.5, 12);
  });
});

describe('symmetry', () => {
  it('p1/p2 perspective rows mirror: diff features negate, invariant features match, labels and heuristic complement', () => {
    const { rows } = rowsOf(log(...BASIC_P1_WIN));
    for (const turn of [1, 2]) {
      const p1 = rowAt(rows, turn, 'p1');
      const p2 = rowAt(rows, turn, 'p2');
      VALUE_FEATURE_NAMES.forEach((name, i) => {
        if (name.endsWith('_diff')) {
          expect(Math.abs(p2.x[i]! + p1.x[i]!)).toBeLessThanOrEqual(1e-12);
        } else {
          expect(Math.abs(p2.x[i]! - p1.x[i]!)).toBeLessThanOrEqual(1e-12);
        }
      });
      expect(p1.y + p2.y).toBe(1);
      expect(Math.abs(p1.heuristic + p2.heuristic - 1)).toBeLessThanOrEqual(1e-12);
    }
  });

  it('relabeling p1<->p2 (and the winner) in the log swaps perspective rows exactly', () => {
    const swap = (text: string) =>
      text
        .replaceAll('p1', '\u0000P')
        .replaceAll('p2', 'p1')
        .replaceAll('\u0000P', 'p2')
        .replaceAll('Alice', '\u0000A')
        .replaceAll('Bob', 'Alice')
        .replaceAll('\u0000A', 'Bob');
    const original = rowsOf(log(...BASIC_P1_WIN)).rows;
    const swapped = rowsOf(swap(log(...BASIC_P1_WIN))).rows;
    for (const turn of [1, 2]) {
      const a = rowAt(original, turn, 'p2');
      const b = rowAt(swapped, turn, 'p1');
      expect(b.x).toEqual(a.x);
      expect(b.y).toBe(a.y);
      expect(Math.abs(b.heuristic - a.heuristic)).toBeLessThanOrEqual(1e-12);
    }
  });
});

describe('leakage', () => {
  const prefix: string[][] = [
    [
      '|turn|1',
      '|move|p1a: Sparky|Thunder Wave|p2a: Lance',
      '|move|p2a: Lance|Outrage|p1a: Sparky',
      '|-damage|p1a: Sparky|80/100',
    ],
    [
      '|turn|2',
      '|move|p1a: Sparky|Thunder Wave|p2a: Lance',
      '|move|p2a: Lance|Outrage|p1a: Sparky',
      '|-damage|p1a: Sparky|60/100',
    ],
  ];

  it('features and heuristic for turns 1-2 are unchanged by later moves, damage, item reveals, or a different winner', () => {
    const a = rowsOf(log(...prefix, ['|win|Alice'])).rows;
    const b = rowsOf(
      log(
        ...prefix,
        [
          '|turn|3',
          '|move|p1a: Sparky|Volt Tackle|p2a: Lance',
          '|-item|p1a: Sparky|Choice Band',
          '|move|p2a: Lance|Outrage|p1a: Sparky',
          '|-damage|p1a: Sparky|10/100',
          '|win|Bob',
        ],
      ),
    ).rows;
    for (const turn of [1, 2]) {
      for (const side of ['p1', 'p2']) {
        expect(rowAt(b, turn, side).x).toEqual(rowAt(a, turn, side).x);
        expect(rowAt(b, turn, side).heuristic).toBe(rowAt(a, turn, side).heuristic);
      }
    }
    // label flips with the (future) winner while features stay put
    expect(rowAt(a, 1, 'p1').y).toBe(1);
    expect(rowAt(b, 1, 'p1').y).toBe(0);
  });

  it('features do not depend on the battle hash (hash identifies the split, never a feature input)', () => {
    const text = log(...BASIC_P1_WIN);
    const a = rowsOf(text, { battleHash: 'a'.repeat(64) }).rows;
    const b = rowsOf(text, { battleHash: 'b'.repeat(64) }).rows;
    for (const turn of [1, 2]) {
      for (const side of ['p1', 'p2']) {
        expect(rowAt(b, turn, side).x).toEqual(rowAt(a, turn, side).x);
        expect(rowAt(b, turn, side).heuristic).toBe(rowAt(a, turn, side).heuristic);
      }
    }
  });
});

describe('heuristic (fixed M7-score logistic approximation)', () => {
  it('is 0.5 for an equal turn-1 position and complements across perspectives', () => {
    const { rows } = rowsOf(log(...BASIC_P1_WIN));
    expect(rowAt(rows, 1, 'p1').heuristic).toBeCloseTo(0.5, 12);
    expect(Math.abs(rowAt(rows, 1, 'p1').heuristic + rowAt(rows, 1, 'p2').heuristic - 1)).toBeLessThanOrEqual(1e-12);
  });

  it('moves toward the side ahead on HP at turn 2', () => {
    const hurt = log(
      [
        '|turn|1',
        '|move|p1a: Sparky|Thunderbolt|p2a: Lance',
        '|-damage|p2a: Lance|30/100',
        '|move|p2a: Lance|Outrage|p1a: Sparky',
      ],
      [
        '|turn|2',
        '|move|p1a: Sparky|Thunderbolt|p2a: Lance',
        '|move|p2a: Lance|Outrage|p1a: Sparky',
        '|win|Alice',
      ],
    );
    const { rows } = rowsOf(hurt);
    expect(rowAt(rows, 2, 'p1').heuristic).toBeGreaterThan(0.6);
    expect(rowAt(rows, 2, 'p2').heuristic).toBeLessThan(0.4);
  });

  it('heuristicProbability: sigmoid symmetry, monotonicity, finite at extremes', () => {
    expect(HEURISTIC_TEMPERATURE).toBeGreaterThan(0);
    expect(heuristicProbability(0)).toBeCloseTo(0.5, 15);
    for (const s of [1, 50, 200, 1000]) {
      expect(Math.abs(heuristicProbability(s) + heuristicProbability(-s) - 1)).toBeLessThanOrEqual(1e-12);
      expect(heuristicProbability(s)).toBeGreaterThan(heuristicProbability(-s));
    }
    expect(Number.isFinite(heuristicProbability(1e9))).toBe(true);
    expect(heuristicProbability(1e9)).toBeLessThanOrEqual(1);
    expect(heuristicProbability(-1e9)).toBeGreaterThanOrEqual(0);
  });
});

describe('skips', () => {
  it('a turn whose active fainted with no replacement emits no rows and is counted', () => {
    const truncated = log(
      [
        '|turn|1',
        '|move|p1a: Sparky|Thunderbolt|p2a: Lance',
        '|-damage|p2a: Lance|0 fnt',
        '|faint|p2a: Lance',
      ],
      ['|turn|2', '|move|p1a: Sparky|Thunderbolt|p2a: Lance'],
      ['|win|Alice'],
    );
    const { rows, counts } = rowsOf(truncated);
    expect(rowAt(rows, 2, 'p1')).toBeUndefined();
    expect(rowAt(rows, 2, 'p2')).toBeUndefined();
    expect(rowAt(rows, 1, 'p1')).toBeDefined();
    expect(counts.skippedNoActive).toBe(2);
  });
});

function fakeRecord(battleLog: string): ReplayRecord {
  const format = 'gen9ou';
  return {
    id: 'id-' + sha256(battleLog).slice(0, 8),
    format,
    players: ['Alice', 'Bob'],
    log: battleLog,
    contentHash: sha256(`${format}\n${battleLog.replace(/\r\n/g, '\n')}`),
    source: 'test',
    retrievedAt: '2026-12-01T00:00:00.000Z',
    winner: 'Alice',
  };
}

describe('extractValues partitions', () => {
  it('assigns train/evaluation by frozen partitions, counts excluded and unclear battles', () => {
    const r1 = fakeRecord(log(...BASIC_P1_WIN));
    const r2 = fakeRecord(log(...BASIC_P2_WIN));
    const r3 = fakeRecord(log(...BASIC_TURNS)); // unclear outcome, in train
    const r4 = fakeRecord(log(...BASIC_P1_WIN).replace('Thunder Wave', 'Quick Attack')); // excluded
    const out = extractValues([r1, r2, r3, r4], {
      train: [r1.contentHash, r3.contentHash],
      evaluation: [r2.contentHash],
      excluded: [r4.contentHash],
    });
    expect(out.trainRows.length).toBeGreaterThan(0);
    expect(out.trainRows.every((r) => r.battleHash === r1.contentHash)).toBe(true);
    expect(out.evaluationRows.every((r) => r.battleHash === r2.contentHash)).toBe(true);
    expect(out.excludedBattles).toBe(1);
    expect(out.trainCounts.skippedUnclearOutcomeBattles).toBe(1);
    expect(out.trainCounts.battles).toBe(2);
    expect(out.evaluationCounts.battles).toBe(1);
  });

  it('throws when a battle hash is in both partitions', () => {
    const r1 = fakeRecord(log(...BASIC_P1_WIN));
    expect(() =>
      extractValues([r1], { train: [r1.contentHash], evaluation: [r1.contentHash] }),
    ).toThrow(/both|overlap|partition/i);
  });
});

it('encodes horizon observations in the same feature order as replay positions', async () => {
  const { PlayerView } = await import('../src/engine/state.js');
  const { extractValueFeatures } = await import('../src/data/value.js');
  const view = new PlayerView('p2');
  for (const line of HEADER.split('\n')) view.apply(line);
  const features = extractValueFeatures({
    turn: 1, player: 'p1', field: view.field(),
    self: { roster: view.snapshot('p1'), active: [], bench: [] },
    opponent: { revealed: view.snapshot('p2'), active: [] },
  });
  expect(features).toEqual(rowsOf(log(...BASIC_P1_WIN)).rows[0]!.x);
});
