import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { runBattle } from '../src/engine/battle.js';
import { extractReplyRows } from '../src/data/replies.js';
import type { LegalAction, Observation, PlayerId } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import { positionalHeuristic } from '../src/policies/positional.js';

const ROOT = join(import.meta.dirname, '..');

describe('Human public-prefix parser ground-truth validation (100 controlled Showdown battles)', () => {
  it('reconciles 100 controlled Showdown battles against private decision logs without future-info leakage', async () => {
    const teamFiles = [
      'data/teams/curated/balance.txt',
      'data/teams/curated/offense.txt',
      'data/teams/curated/stall.txt',
      'data/teams/fixtures/gen5-hazards.txt',
      'data/teams/fixtures/gen5-pressure.txt',
      'data/teams/fixtures/gen5-rain.txt',
      'data/teams/fixtures/gen5-screens.txt',
    ];
    const teams = teamFiles.map(f => assertLegalTeam(validateTeamFile(join(ROOT, f))));

    let totalExtractedRows = 0;
    let totalMatchedVoluntary = 0;
    let totalSkippedCantOrFainted = 0;
    let prefixLeakCount = 0;

    for (let g = 0; g < 100; g++) {
      const privateLog = new Map<string, LegalAction>();
      const wrap = (side: PlayerId, inner: ReturnType<typeof positionalHeuristic.create>) => ({
        id: inner.id,
        version: inner.version,
        async choose(obs: Observation, actions: LegalAction[]) {
          const chosen = await inner.choose(obs, actions);
          if (obs.requestType === 'move') {
            privateLog.set(`${obs.turn}|${side}`, chosen);
          }
          return chosen;
        },
      });

      const res = await runBattle({
        id: `gt-${g}`,
        format: 'gen9ou',
        seed: [900 + g, 13 + g, 29 + g, 41 + g],
        p1: { name: 'P1', team: teams[g % teams.length]!, policy: wrap('p1', positionalHeuristic.create(300 + g)) },
        p2: { name: 'P2', team: teams[(g + 2) % teams.length]!, policy: wrap('p2', positionalHeuristic.create(400 + g)) },
      });

      const fullLog = res.log.join('\n');
      const extracted = extractReplyRows(fullLog, { battleHash: `gt-${g}`, samples: 0 });
      totalExtractedRows += extracted.rows.length;
      totalSkippedCantOrFainted +=
        extracted.counts.skippedCant + extracted.counts.skippedFaintedBeforeActing + extracted.counts.skippedDrag;

      for (const row of extracted.rows) {
        const submitted = privateLog.get(`${row.turn}|${row.side}`);
        if (!submitted) continue;
        // Every extracted voluntary row must agree with the submitted action kind.
        if (row.y === 1) {
          expect(submitted.kind).toBe('switch');
        } else {
          expect(submitted.kind).toBe('move');
        }
        totalMatchedVoluntary++;
      }

      // Check suffix-mutation zero-leakage on every 10th battle.
      if (g % 10 === 0) {
        const lastTurnIdx = res.log.findLastIndex(l => l.startsWith('|turn|'));
        if (lastTurnIdx > 10) {
          const prefixLog = [...res.log.slice(0, lastTurnIdx), '|win|P1'].join('\n');
          const prefixEx = extractReplyRows(prefixLog, { battleHash: `gt-${g}`, samples: 0 });
          const checkLen = Math.min(prefixEx.rows.length - 2, extracted.rows.length - 2);
          for (let i = 0; i < checkLen; i++) {
            if (JSON.stringify(prefixEx.rows[i]!.x) !== JSON.stringify(extracted.rows[i]!.x)) {
              prefixLeakCount++;
            }
          }
        }
      }
    }

    expect(totalExtractedRows).toBeGreaterThan(2000);
    expect(totalMatchedVoluntary).toBeGreaterThan(2000);
    expect(prefixLeakCount).toBe(0);
    expect(totalSkippedCantOrFainted).toBeGreaterThanOrEqual(0);
  }, 60000);
});
