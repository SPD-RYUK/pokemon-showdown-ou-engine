import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  SHORT_GAME_MAX_TURNS,
  auditLabels,
  inspectLabels,
} from '../scripts/gen5-labels.js';

const HEADER = [
  '|gametype|singles',
  '|player|p1|Alice|alice|1500',
  '|player|p2|Bob|bob|1500',
  '|gen|9',
  '|tier|[Gen 9] OU',
  '|rated|',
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

const battle = (turns: string[][], ending = '|win|Bob') =>
  [HEADER, ...turns.map((lines) => lines.join('\n')), ending].join('\n');

const bothSplash = (turn: number, p1Nick = 'Sparky') => [
  `|turn|${turn}`,
  `|move|p1a: ${p1Nick}|Splash|p2a: Lance`,
  '|move|p2a: Lance|Splash|p1a: Sparky',
];

const splashBattle = (turnCount: number, ending = '|win|Bob') =>
  battle(Array.from({ length: turnCount }, (_, i) => bothSplash(i + 1)), ending);

const CLEAN = battle([
  [
    '|turn|1',
    '|move|p1a: Sparky|Thunderbolt|p2a: Lance',
    '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
  ],
  [
    '|turn|2',
    '|switch|p1a: Mew|Mew|100/100',
    '|move|p2a: Lance|Dragon Claw|p1a: Mew',
  ],
  bothSplash(3, 'Mew'),
  bothSplash(4, 'Mew'),
  bothSplash(5, 'Mew'),
]);

const ZERO_REASONS = {
  struggle: 0,
  calledMove: 0,
  lockedMove: 0,
  encoreLocked: 0,
  pivotMove: 0,
  chargedMove: 0,
};

describe('inspectLabels clean labels mirror extractReplyRows', () => {
  it('voluntary switch and ordinary moves are clean, pivot-style switches are not switch rows', () => {
    const result = inspectLabels(CLEAN);
    expect(result).toMatchObject({
      turns: 5,
      hasWinner: true,
      tie: false,
      forfeit: false,
      shortGame: false,
      cleanGame: true,
      rows: 10,
      cleanRows: 10,
      riskyRows: 0,
      cleanSwitchRows: 1,
      cleanMoveRows: 9,
      riskySwitchRows: 0,
      riskyMoveRows: 0,
      reconciled: true,
    });
    expect(result.reasons).toEqual(ZERO_REASONS);
    expect(JSON.stringify(result)).not.toMatch(/Alice|Bob|Sparky|Lance/);
  });
});

describe('risky executed moves', () => {
  it('Struggle is a forced executed move, not a clean choice', () => {
    const result = inspectLabels(
      battle([
        [
          '|turn|1',
          '|move|p1a: Sparky|Struggle|p2a: Lance',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
      ]),
    );
    expect(result.rows).toBe(2);
    expect(result.reasons).toEqual({ ...ZERO_REASONS, struggle: 1 });
    expect(result.cleanRows).toBe(1);
    expect(result.riskyMoveRows).toBe(1);
  });

  it('Sleep Talk caller and its called execution are calledMove', () => {
    const result = inspectLabels(
      battle([
        [
          '|turn|1',
          '|move|p1a: Sparky|Sleep Talk|p1a: Sparky',
          '|move|p1a: Sparky|Fire Punch|p2a: Lance|[from]move: Sleep Talk',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
      ]),
    );
    expect(result.reasons).toEqual({ ...ZERO_REASONS, calledMove: 1 });
    expect(result.cleanRows).toBe(1);
  });

  it('a first move line carrying [from]move is a called move', () => {
    const result = inspectLabels(
      battle([
        [
          '|turn|1',
          '|move|p1a: Sparky|Dragon Dance|p2a: Lance|[from]move: Dancer',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
      ]),
    );
    expect(result.reasons).toEqual({ ...ZERO_REASONS, calledMove: 1 });
  });

  it('second and later Outrage executions by the same active are lockedMove only', () => {
    const result = inspectLabels(
      battle([
        [
          '|turn|1',
          '|move|p1a: Sparky|Outrage|p2a: Lance',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
        [
          '|turn|2',
          '|move|p1a: Sparky|Outrage|p2a: Lance',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
      ]),
    );
    expect(result.rows).toBe(4);
    expect(result.reasons).toEqual({ ...ZERO_REASONS, lockedMove: 1 });
    expect(result.cleanRows).toBe(3);
  });

  it('a move repeated under Encore is encoreLocked', () => {
    const result = inspectLabels(
      battle([
        [
          '|turn|1',
          '|move|p1a: Sparky|Thunder Wave|p2a: Lance',
          '|move|p2a: Lance|Encore|p1a: Sparky',
          '|-start|p1a: Sparky|Encore',
        ],
        [
          '|turn|2',
          '|move|p1a: Sparky|Thunder Wave|p2a: Lance',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
      ]),
    );
    expect(result.reasons).toEqual({ ...ZERO_REASONS, encoreLocked: 1 });
    expect(result.cleanRows).toBe(3);
  });

  it('pivot move followed by switch-in is pivotMove and stays a move row', () => {
    const result = inspectLabels(
      battle([
        [
          '|turn|1',
          '|move|p1a: Sparky|Volt Switch|p2a: Lance',
          '|switch|p1a: Mew|Mew|100/100',
          '|move|p2a: Lance|Dragon Claw|p1a: Mew',
        ],
      ]),
    );
    expect(result.rows).toBe(2);
    expect(result.reasons).toEqual({ ...ZERO_REASONS, pivotMove: 1 });
    expect(result.pivotOnlyMoveRows).toBe(1);
    expect(result.cleanSwitchRows).toBe(0);
    expect(result.riskyMoveRows).toBe(1);
  });

  it('a charged move executed next turn is chargedMove; the choice turn (move + -prepare) stays clean', () => {
    const result = inspectLabels(
      battle([
        [
          '|turn|1',
          '|move|p1a: Sparky|Solar Beam|p2a: Lance',
          '|-prepare|p1a: Sparky|Solar Beam|p2a: Lance',
          '|move|p2a: Lance|Dragon Dance|p2a: Lance',
        ],
        [
          '|turn|2',
          '|move|p1a: Sparky|Solar Beam|p2a: Lance',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
      ]),
    );
    expect(result.rows).toBe(4);
    expect(result.reasons).toEqual({ ...ZERO_REASONS, chargedMove: 1 });
    expect(result.cleanRows).toBe(3);
  });
});

describe('involuntary, ambiguous and prevented actions are skipped, not labels', () => {
  it('recharge cant is skippedCant split out as cantRecharge; the recharge-causing move stays clean', () => {
    const result = inspectLabels(
      battle([
        [
          '|turn|1',
          '|move|p1a: Sparky|Hyper Beam|p2a: Lance',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
        [
          '|turn|2',
          '|cant|p1a: Sparky|recharge',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
      ]),
    );
    expect(result.rows).toBe(3);
    expect(result.cleanRows).toBe(3);
    expect(result.reasons).toEqual(ZERO_REASONS);
    expect(result.skipped.cant).toBe(1);
    expect(result.skipped.cantRecharge).toBe(1);
  });

  it('non-recharge cant is counted in cant but not cantRecharge', () => {
    const result = inspectLabels(
      battle([
        [
          '|turn|1',
          '|move|p1a: Sparky|Thunder Wave|p2a: Lance',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
        [
          '|turn|2',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
          '|cant|p1a: Sparky|flinch',
        ],
      ]),
    );
    expect(result.skipped.cant).toBe(1);
    expect(result.skipped.cantRecharge).toBe(0);
  });

  it('drag is an involuntary switch: skippedDrag and no switch row', () => {
    const result = inspectLabels(
      battle([
        [
          '|turn|1',
          '|move|p1a: Sparky|Thunder Wave|p2a: Lance',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
        [
          '|turn|2',
          '|drag|p1a: Sparky|Pikachu, M|80/100',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
      ]),
    );
    expect(result.skipped.drag).toBe(1);
    expect(result.cleanSwitchRows).toBe(0);
    expect(result.rows).toBe(3);
  });

  it('replace (ambiguous identity) is skippedReplace and no row', () => {
    const result = inspectLabels(
      battle([
        [
          '|turn|1',
          '|move|p1a: Sparky|Thunder Wave|p2a: Lance',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
        [
          '|turn|2',
          '|replace|p1a: Sparky|Pikachu, M|100/100',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
        ],
      ]),
    );
    expect(result.skipped.replace).toBe(1);
    expect(result.rows).toBe(3);
  });

  it('switch after opponent move (eject-style) is skippedSwitchAfterMove, not voluntary', () => {
    const result = inspectLabels(
      battle([
        [
          '|turn|1',
          '|move|p2a: Lance|Dragon Claw|p1a: Sparky',
          '|-enditem|p1a: Sparky|Eject Button|[from] move: Dragon Claw',
          '|switch|p1a: Mew|Mew|100/100',
        ],
      ]),
    );
    expect(result.rows).toBe(1);
    expect(result.skipped.switchAfterMove).toBe(1);
    expect(result.cleanSwitchRows).toBe(0);
  });
});

describe('game-level forfeit, short and tie detection', () => {
  it('short threshold: at most SHORT_GAME_MAX_TURNS turns is short', () => {
    expect(SHORT_GAME_MAX_TURNS).toBe(4);
    expect(inspectLabels(splashBattle(4))).toMatchObject({
      turns: 4,
      shortGame: true,
      cleanGame: false,
    });
    expect(inspectLabels(splashBattle(5))).toMatchObject({
      turns: 5,
      shortGame: false,
      cleanGame: true,
    });
  });

  it('forfeit is detected from the -message forfeit line, not from a win line alone', () => {
    const result = inspectLabels(
      splashBattle(5, '|-message|Alice forfeited.\n|win|Bob'),
    );
    expect(result.forfeit).toBe(true);
    expect(result.shortGame).toBe(false);
    expect(result.cleanGame).toBe(false);
    expect(inspectLabels(splashBattle(5)).forfeit).toBe(false);
  });

  it('tie has no winner and is not a clean game', () => {
    const result = inspectLabels(splashBattle(5, '|tie'));
    expect(result).toMatchObject({ tie: true, hasWinner: false, cleanGame: false });
  });
});

describe('auditLabels streaming CLI core', () => {
  it('streams jsonl, counts invalid records, reports with/without strata, and emits no raw names', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'gen5-labels-'));
    const input = join(dir, 'in.jsonl');
    const output = join(dir, 'out.json');
    const forfeitLong = splashBattle(5, '|-message|Alice forfeited.\n|win|Bob');
    writeFileSync(
      input,
      [
        JSON.stringify({ id: 'x1', log: CLEAN }),
        JSON.stringify({ id: 'x2', log: forfeitLong }),
        'not-json',
        JSON.stringify({ id: 'x3' }),
        '',
      ].join('\n'),
    );
    const report = await auditLabels(input, output);
    expect(report.records).toBe(4);
    expect(report.invalidRecords).toBe(2);
    expect(report.inputSha256).toMatch(/^[0-9a-f]{64}$/);
    expect(report.games).toMatchObject({
      total: 2,
      withWinner: 2,
      ties: 0,
      forfeits: 1,
      shortGames: 0,
      forfeitOrShortGames: 1,
      cleanGames: 1,
    });
    expect(report.strata.all).toMatchObject({ games: 2, rows: 20, cleanRows: 20 });
    expect(report.strata.withoutForfeits.games).toBe(1);
    expect(report.strata.withoutShortGames.games).toBe(2);
    expect(report.strata.withoutForfeitOrShortGames).toMatchObject({
      games: 1,
      rows: 10,
      cleanRows: 10,
    });
    expect(report.thresholds.shortGameMaxTurns).toBe(4);
    const text = readFileSync(output, 'utf8');
    expect(JSON.parse(text)).toMatchObject({ records: 4, invalidRecords: 2 });
    expect(text).not.toMatch(/Alice|Bob|Sparky|Lance/);
  });
});
