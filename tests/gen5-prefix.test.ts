import { it, expect } from 'vitest';
import { inspectReplay } from '../scripts/gen5-prefix.js';

const log = [
  '|player|p1|Alice|1|1700', '|player|p2|Bob|2|1500', '|tier|[Gen 9] OU', '|rated|', '|start',
  '|switch|p1a: Sparky|Pikachu|100/100', '|switch|p2a: Lance|Dragonite|100/100', '|turn|1',
  '|move|p1a: Sparky|Volt Switch|p2a: Lance', '|switch|p1a: Swap|Mew|100/100',
  '|move|p2a: Lance|Dragon Dance|p2a: Lance', '|turn|2', '|cant|p1a: Swap|par',
  '|move|p2a: Lance|Outrage|p1a: Swap', '|win|Bob',
].join('\n');

it('checks both perspectives before either action and excludes pivot replacements and cant', () => {
  const result = inspectReplay(log);
  expect(result.replies).toMatchObject({ rows: 3, switchRows: 0, skippedCant: 1 });
  expect(result.values.rows).toBe(4);
  expect(result.prefixChecks).toBe(2);
  expect(JSON.stringify(result)).not.toMatch(/Alice|Bob|Sparky/);
});

it('refuses invalid formats and distinguishes missing winners', () => {
  expect(() => inspectReplay(log.replace('OU', 'UU'))).toThrow(/format/);
  expect(inspectReplay(log.replace('|win|Bob','')).values.skippedUnclearOutcomeBattles).toBe(1);
});

it('also checks the final turn after earlier battle events', () => {
  expect(inspectReplay(log)).toMatchObject({ laterReplyChecks: 1, laterValueChecks: 2 });
});
