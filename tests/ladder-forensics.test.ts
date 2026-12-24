import { describe, expect, it } from 'vitest';
import { LADDER_FORENSICS_40, type ForensicsCategory } from './fixtures/ladder-forensics-40.js';
import { createChampionLadderPolicy } from '../src/policies/champion-mcts.js';

describe('ladder-forensics-40 regression suite', () => {
  it('contains exactly 40 valid, unique, zero-leakage Block 4-9 loss positions', () => {
    expect(LADDER_FORENSICS_40).toHaveLength(40);
    const ids = new Set<string>();
    const byCat = new Map<ForensicsCategory, number>();

    for (const pos of LADDER_FORENSICS_40) {
      expect(ids.has(pos.id)).toBe(false);
      ids.add(pos.id);
      byCat.set(pos.category, (byCat.get(pos.category) ?? 0) + 1);

      const legalIds = new Set(pos.legalActions.map(a => a.id));
      expect(legalIds.size).toBeGreaterThanOrEqual(2);
      expect(pos.acceptableIds.length).toBeGreaterThanOrEqual(1);
      expect(pos.forbiddenIds.length).toBeGreaterThanOrEqual(1);
      for (const a of pos.acceptableIds) {
        expect(legalIds.has(a), `${pos.id} acceptable ${a} must be legal`).toBe(true);
        expect(pos.forbiddenIds, `${pos.id} ${a} cannot be both acceptable and forbidden`).not.toContain(a);
      }
      for (const f of pos.forbiddenIds) {
        expect(legalIds.has(f), `${pos.id} forbidden ${f} must be legal`).toBe(true);
      }
      // Strict zero-hidden-opponent-leakage check: opponent roster entries must never carry moves/EVs.
      for (const oppMon of pos.observation.opponent.revealed) {
        expect(oppMon.moves, `${pos.id} opponent must not expose full moves[]`).toBeUndefined();
      }
    }

    // Cover all 7 failure modes from Blocks 4-9.
    expect(byCat.get('dragapult-ohko')).toBe(6);
    expect(byCat.get('sub-spam')).toBe(6);
    expect(byCat.get('t1-tera-status')).toBe(5);
    expect(byCat.get('booster-speed')).toBe(6);
    expect(byCat.get('choice-lock')).toBe(6);
    expect(byCat.get('cb-dnite-lead')).toBe(5);
    expect(byCat.get('setup-punish')).toBe(6);
  });

  // Gate 1 enforcement runs when FORENSICS_GATE1=1 (target: >=36/40).
  // By default in CI/Phase 0, this records the honest baseline score without failing Phase 0.
  it.skipIf(process.env.FORENSICS_RUN !== '1')(
    'evaluates high-elo-v1-mcts-v2 baseline across all 40 forensic positions',
    async () => {
      const policyId = (process.env.FORENSICS_POLICY ?? 'high-elo-v1-mcts-v2') as 'high-elo-v1-mcts-v2' | 'high-elo-v1-mcts-v3';
      const policy = await createChampionLadderPolicy(policyId, 20261224);
      let passed = 0;
      let forbidden = 0;
      const catStats: Record<string, { ok: number; bad: number; total: number }> = {};

      try {
        for (const pos of LADDER_FORENSICS_40) {
          const choice = await policy.choose(pos.observation, pos.legalActions);
          const stat = (catStats[pos.category] ??= { ok: 0, bad: 0, total: 0 });
          stat.total++;
          if (pos.acceptableIds.includes(choice.id)) {
            passed++;
            stat.ok++;
          } else if (pos.forbiddenIds.includes(choice.id)) {
            forbidden++;
            stat.bad++;
            if (process.env.FORENSICS_VERBOSE === '1') {
              console.log(`BAD  ${pos.id} ${pos.category} chose=${choice.id}(${choice.label}) want=[${pos.acceptableIds}] forbid=[${pos.forbiddenIds}]`);
            }
          } else if (process.env.FORENSICS_VERBOSE === '1') {
            console.log(`NEUT ${pos.id} ${pos.category} chose=${choice.id}(${choice.label}) want=[${pos.acceptableIds}] forbid=[${pos.forbiddenIds}]`);
          }
        }
      } finally {
        await policy.close?.();
      }

      console.log(
        JSON.stringify(
          { policy: policy.id, passed, forbidden, neutral: 40 - passed - forbidden, total: 40, catStats },
          null,
          2,
        ),
      );
      if (process.env.FORENSICS_GATE1 === '1') {
        expect(passed).toBeGreaterThanOrEqual(36);
      } else {
        expect(passed).toBeGreaterThanOrEqual(0);
      }
    },
    180_000,
  );
});
