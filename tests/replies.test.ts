import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { ReplayRecord } from '../src/data/replay-archive.js';
import {
  REPLIES_FEATURE_NAMES,
  extractReplies,
  extractReplyRows,
  verifyFrozenDataset,
  type RepliesPrior,
} from '../src/data/replies.js';

const toId = (v: string) => v.toLowerCase().replace(/[^a-z0-9]/g, '');
const sha256 = (s: string) => createHash('sha256').update(s).digest('hex');

const PRIOR: RepliesPrior = {
  pikachu: { moves: { thunderwave: 0.5, quickattack: 0.3, irontail: 0.2 } },
  dragonite: { moves: { outrage: 0.5, dragonclaw: 0.3, extremespeed: 0.2 } },
  blissey: { moves: { softboiled: 0.6, seismicoss: 0.4 } },
  mew: { moves: { pound: 0.5, psychic: 0.5 } },
};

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

const BASIC = log(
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
);

const opts = { battleHash: 'a'.repeat(64), prior: PRIOR, samples: 8 };
const rowAt = (rows: ReturnType<typeof extractReplyRows>['rows'], turn: number, side: string) =>
  rows.find((r) => r.turn === turn && r.side === side)!;

describe('extractReplyRows labels', () => {
  it('labels voluntary switch y=1 (pre-move switch) and moves y=0 with normalized moveId, both sides', () => {
    const { rows, counts } = extractReplyRows(BASIC, opts);
    expect(rows).toHaveLength(4);
    expect(rowAt(rows, 1, 'p1')).toMatchObject({ y: 0, moveId: 'thunderwave', species: 'Pikachu' });
    expect(rowAt(rows, 1, 'p2')).toMatchObject({ y: 0, moveId: 'outrage', species: 'Dragonite' });
    expect(rowAt(rows, 2, 'p1')).toMatchObject({ y: 1, moveId: null, species: 'Pikachu' });
    expect(rowAt(rows, 2, 'p2')).toMatchObject({ y: 0, moveId: 'outrage', species: 'Dragonite' });
    expect(counts.rows).toBe(4);
    expect(counts.switchRows).toBe(1);
    expect(counts.moveRows).toBe(3);
  });

  it('every row has fixed-length finite sanitized numeric features', () => {
    const { rows } = extractReplyRows(BASIC, opts);
    for (const r of rows) {
      expect(r.x).toHaveLength(REPLIES_FEATURE_NAMES.length);
      expect(r.x.every((v) => typeof v === 'number' && Number.isFinite(v))).toBe(true);
      expect(r.battleHash).toBe('a'.repeat(64));
    }
  });

  it('moveProbs: revealed preturn move gets positive mass, probabilities sum to ~1 when present', () => {
    const { rows } = extractReplyRows(BASIC, opts);
    const t2p1 = rowAt(rows, 2, 'p1'); // actor Pikachu revealed Thunder Wave on turn 1
    expect(t2p1.moveProbs['thunderwave']).toBeGreaterThan(0);
    const t2p2 = rowAt(rows, 2, 'p2'); // actor Dragonite revealed Outrage on turn 1
    expect(t2p2.moveProbs['outrage']).toBeGreaterThan(0);
    for (const r of rows) {
      const keys = Object.keys(r.moveProbs);
      if (keys.length > 0) {
        const sum = keys.reduce((s, k) => s + r.moveProbs[k]!, 0);
        expect(sum).toBeCloseTo(1, 6);
        expect(keys.every((k) => k === toId(k) && k.length > 0)).toBe(true);
      }
    }
  });

  it('pivot move (move then switch-in same turn) is a move, not a switch', () => {
    const pivot = log([
      '|turn|1',
      '|move|p1a: Sparky|Volt Switch|p2a: Lance',
      '|switch|p1a: Mew|Mew|100/100',
      '|move|p2a: Lance|Outrage|p1a: Mew',
    ]);
    const { rows, counts } = extractReplyRows(pivot, opts);
    expect(rowAt(rows, 1, 'p1')).toMatchObject({ y: 0, moveId: 'voltswitch', species: 'Pikachu' });
    expect(counts.switchRows).toBe(0);
  });
});

describe('forced / ambiguous events are skipped with counts', () => {
  it('faint replacement before next turn is not a voluntary switch; fainted-before-acting side skipped', () => {
    const faintLog = log(
      [
        '|turn|1',
        '|move|p1a: Sparky|Thunderbolt|p2a: Lance',
        '|-damage|p2a: Lance|0 fnt',
        '|faint|p2a: Lance',
        '|switch|p2a: Blissey|Blissey, F|100/100',
      ],
      [
        '|turn|2',
        '|move|p1a: Sparky|Thunder Wave|p2a: Blissey',
        '|move|p2a: Blissey|Soft-Boiled|p2a: Blissey',
      ],
    );
    const { rows, counts } = extractReplyRows(faintLog, opts);
    expect(rowAt(rows, 1, 'p2')).toBeUndefined();
    expect(rowAt(rows, 2, 'p2')).toMatchObject({ y: 0, moveId: 'softboiled', species: 'Blissey' });
    expect(counts.skippedFaintedBeforeActing).toBeGreaterThanOrEqual(1);
    expect(counts.switchRows).toBe(0);
  });

  it('|drag| forced switch: side skipped, opponent row kept', () => {
    const dragLog = log(
      ['|turn|1', '|move|p1a: Sparky|Thunder Wave|p2a: Lance', '|move|p2a: Lance|Outrage|p1a: Sparky'],
      [
        '|turn|2',
        '|drag|p1a: Sparky|Pikachu, M|80/100',
        '|move|p2a: Lance|Outrage|p1a: Sparky',
      ],
    );
    const { rows, counts } = extractReplyRows(dragLog, opts);
    expect(rowAt(rows, 2, 'p1')).toBeUndefined();
    expect(rowAt(rows, 2, 'p2')?.y).toBe(0);
    expect(counts.skippedDrag).toBe(1);
  });

  it('|cant| (flinch/para) with no move line: skipped as ambiguous cant', () => {
    const cantLog = log(
      ['|turn|1', '|move|p1a: Sparky|Thunder Wave|p2a: Lance', '|move|p2a: Lance|Outrage|p1a: Sparky'],
      ['|turn|2', '|move|p2a: Lance|Outrage|p1a: Sparky', '|cant|p1a: Sparky|flinch'],
    );
    const { rows, counts } = extractReplyRows(cantLog, opts);
    expect(rowAt(rows, 2, 'p1')).toBeUndefined();
    expect(counts.skippedCant).toBe(1);
  });

  it('switch after opponent move (eject-style forced) for not-yet-acted side is skipped, not voluntary', () => {
    const ejectLog = log([
      '|turn|1',
      '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
      '|-enditem|p1a: Sparky|Eject Button|[from] move: Dragon Claw',
      '|switch|p1a: Mew|Mew|100/100',
    ]);
    const { rows, counts } = extractReplyRows(ejectLog, opts);
    expect(rowAt(rows, 1, 'p1')).toBeUndefined();
    expect(rowAt(rows, 1, 'p2')?.y).toBe(0);
    expect(counts.skippedSwitchAfterMove).toBe(1);
  });
});

describe('leakage', () => {
  const base = log(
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
  );
  it("samples independently of the full replay hash", () => {
    const sample = (battleHash: string) => extractReplyRows(base.replaceAll('Pikachu','Great Tusk').replaceAll('Dragonite','Dragapult'), {...opts, battleHash, samples: 1}).rows.map(row => row.moveProbs);
    for (const digit of "123456789") expect(sample(digit.repeat(64))).toEqual(sample(opts.battleHash));
  });
  const withFuture = (turn3: string[]) =>
    log(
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
      turn3,
    );

  it('turn-2 features and moveProbs are identical regardless of later reveals/damage', () => {
    const a = extractReplyRows(
      withFuture(['|turn|3', '|move|p1a: Sparky|Volt Tackle|p2a: Lance', '|-item|p1a: Sparky|Choice Band', '|move|p2a: Lance|Outrage|p1a: Sparky', '|-damage|p1a: Sparky|10/100']),
      opts,
    ).rows;
    const b = extractReplyRows(
      withFuture(['|turn|3', '|move|p1a: Sparky|Splash|p1a: Sparky', '|move|p2a: Lance|Dragon Claw|p1a: Sparky', '|-damage|p1a: Sparky|55/100']),
      {...opts, battleHash:'b'.repeat(64)},
    ).rows;
    const baseRows = extractReplyRows(base, opts).rows;
    for (const side of ['p1', 'p2'] as const) {
      expect(rowAt(a, 2, side).x).toEqual(rowAt(baseRows, 2, side).x);
      expect(rowAt(a, 2, side).x).toEqual(rowAt(b, 2, side).x);
      expect(rowAt(a, 2, side).moveProbs).toEqual(rowAt(baseRows, 2, side).moveProbs);
      expect(rowAt(a, 2, side).moveProbs).toEqual(rowAt(b, 2, side).moveProbs);
    }
    // future item reveal must not leak into turn-2 actor_item_known
    const idx = REPLIES_FEATURE_NAMES.indexOf('actor_item_known');
    expect(idx).toBeGreaterThanOrEqual(0);
    expect(rowAt(a, 2, 'p1').x[idx]).toBe(0);
  });

  it('turn-1 rows use only lead-switch state (no turn-1 move leaks into revealed counts)', () => {
    const { rows } = extractReplyRows(BASIC, opts);
    const idx = REPLIES_FEATURE_NAMES.indexOf('actor_revealed_moves');
    expect(rowAt(rows, 1, 'p1').x[idx]).toBe(0); // turn1 preturn: nothing revealed yet
    // turn2 p1 actor Pikachu revealed Thunder Wave preturn -> 1/4
    expect(rowAt(rows, 2, 'p1').x[idx]).toBeCloseTo(0.25, 10);
  });
});

describe('unseen moves are not dropped', () => {
  it('a move absent from prior/moveProbs still yields a y=0 row with that moveId', () => {
    const unseen = log([
      '|turn|1',
      '|move|p1a: Sparky|Splash|p1a: Sparky',
      '|move|p2a: Lance|Outrage|p1a: Sparky',
    ]);
    const { rows } = extractReplyRows(unseen, opts);
    const r = rowAt(rows, 1, 'p1');
    expect(r).toMatchObject({ y: 0, moveId: 'splash' });
    expect(r.moveProbs['splash']).toBeUndefined(); // not predicted, row retained anyway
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

describe('extractReplies partitions', () => {
  it('assigns train/evaluation by frozen partitions and counts excluded battles', () => {
    const r1 = fakeRecord(BASIC);
    const r2 = fakeRecord(log(['|turn|1', '|move|p1a: Sparky|Thunder Wave|p2a: Lance', '|move|p2a: Lance|Outrage|p1a: Sparky']));
    const r3 = fakeRecord(BASIC.replace('Thunder Wave', 'Quick Attack'));
    const out = extractReplies([r1, r2, r3], {
      train: [r1.contentHash],
      evaluation: [r2.contentHash],
      excluded: [r3.contentHash],
    }, { prior: PRIOR, samples: 4 });
    expect(out.trainRows.length).toBeGreaterThan(0);
    expect(out.trainRows.every((r) => r.battleHash === r1.contentHash)).toBe(true);
    expect(out.evaluationRows.every((r) => r.battleHash === r2.contentHash)).toBe(true);
    expect(out.excludedBattles).toBe(1);
    expect(out.trainCounts.battles).toBe(1);
    expect(out.evaluationCounts.battles).toBe(1);
  });

  it('throws when a battle hash is in both partitions (split verification)', () => {
    const r1 = fakeRecord(BASIC);
    expect(() =>
      extractReplies([r1], { train: [r1.contentHash], evaluation: [r1.contentHash] }, { prior: PRIOR, samples: 1 }),
    ).toThrow(/both|overlap|partition/i);
  });
});

describe('verifyFrozenDataset', () => {
  function writeFixture(): string {
    const dir = mkdtempSync(join(tmpdir(), 'replies-freeze-'));
    const rec = fakeRecord(BASIC);
    const battles = JSON.stringify(rec) + '\n';
    const partitions = JSON.stringify({
      cutoff: '2026-10-01',
      minRating: 1700,
      train: [rec.contentHash],
      evaluation: [],
      highRated: [],
      excluded: [],
    });
    const files: Record<string, string> = {
      'battles.jsonl': battles,
      'partitions.json': partitions,
      'prior.json': JSON.stringify(PRIOR),
      'usage.json': '{}',
      'selection.json': '{}',
    };
    for (const [name, content] of Object.entries(files)) writeFileSync(join(dir, name), content);
    const hashes: Record<string, string> = {};
    for (const [name, content] of Object.entries(files)) hashes[name] = sha256(content);
    writeFileSync(
      join(dir, 'manifest.json'),
      JSON.stringify({ schemaVersion: 1, cutoff: '2026-10-01', hashes, selectionHash: hashes['selection.json'] }),
    );
    return dir;
  }

  it('accepts a consistent frozen directory', () => {
    const dir = writeFixture();
    const verified = verifyFrozenDataset(dir);
    expect(verified.records).toHaveLength(1);
    expect(verified.partitions.train).toEqual([verified.records[0]!.contentHash]);
    expect(verified.prior).toEqual(PRIOR);
  });

  it('rejects tampered file content (hash mismatch)', () => {
    const dir = writeFixture();
    const battles = readFileSync(join(dir, 'battles.jsonl'), 'utf8').replace('Thunder Wave', 'Splash');
    writeFileSync(join(dir, 'battles.jsonl'), battles);
    expect(() => verifyFrozenDataset(dir)).toThrow(/hash/i);
  });
});
