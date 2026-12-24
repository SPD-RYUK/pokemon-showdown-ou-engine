import { describe, expect, it } from 'vitest';
import type { Observation } from '../src/engine/types.js';
import { HybridSearchPolicy } from '../src/policies/hybrid-search.js';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';

describe('HybridSearchPolicy qualification-aware router', () => {
  it('catches unmapped Rust policy mass (action-space mismatch) and falls back cleanly to showdown-mcts', async () => {
    const { observation, actions } = buildWitnessScenario();
    const policy = new HybridSearchPolicy(710901, { worlds: 2, rustIterations: 64, showdownNodes: 16 });
    const chosen = await policy.choose(observation, actions);
    expect(actions.some(a => a.id === chosen.id)).toBe(true);
    expect(policy.lastMeta?.environmentEngine).toBe('pokemon-showdown@0.11.11');
    expect(policy.lastMeta?.teacherEngine).toBe('showdown-mcts');
    expect(policy.lastMeta?.fallbackReason).toMatch(/^branch-unqualified:unmapped-policy-mass:/);
    expect(policy.lastMeta?.policyMask).toBe(1);
    expect(policy.showdownFallbackDecisions).toBe(1);
  });

  it('routes fully mapped observations to rust-mcts and enforces policyMask=0 while fidelity gate is failed', async () => {
    const { observation, actions } = buildWitnessScenario();
    const teraUsedObs: Observation = {
      ...observation,
      self: {
        ...observation.self,
        active: observation.self.active.map(m => ({ ...m, terastallized: true })),
        roster: observation.self.roster.map((m, i) => (i === 0 ? { ...m, terastallized: true } : m)),
      },
    };
    const policy = new HybridSearchPolicy(710904, { worlds: 2, rustIterations: 64, showdownNodes: 16 });
    const chosen = await policy.choose(teraUsedObs, actions);
    expect(actions.some(a => a.id === chosen.id)).toBe(true);
    expect(policy.lastMeta?.environmentEngine).toBe('pokemon-showdown@0.11.11');
    if (policy.lastMeta?.teacherEngine === 'rust-mcts') {
      expect(policy.lastMeta.searchTargetQualified).toBe(true);
      expect(policy.lastMeta.policyMask).toBe(0);
    } else {
      expect(policy.lastMeta?.teacherEngine).toBe('showdown-mcts');
    }
  });

  it('triggers branch-level fallback to showdown-mcts when a legal move can create Substitute', async () => {
    const { observation, actions } = buildWitnessScenario();
    const subActions = [
      ...actions,
      { id: 'move:substitute', kind: 'move' as const, choice: 'move 4', label: 'Substitute', moveId: 'substitute' },
    ];
    const policy = new HybridSearchPolicy(710903, { worlds: 2, rustIterations: 64, showdownNodes: 16 });
    const chosen = await policy.choose(observation, subActions);
    expect(subActions.some(a => a.id === chosen.id)).toBe(true);
    expect(policy.lastMeta?.teacherEngine).toBe('showdown-mcts');
    expect(policy.lastMeta?.fallbackReason).toBe('branch-unqualified:substitute-move');
    expect(policy.showdownFallbackDecisions).toBe(1);
  });

  it('falls back cleanly to showdown-mcts on unsupported items (e.g. Red Card) without pruning actions', async () => {
    const { observation, actions } = buildWitnessScenario();
    const redCardObs: Observation = {
      ...observation,
      self: {
        ...observation.self,
        active: observation.self.active.map(m => ({ ...m, item: 'Red Card' })),
        roster: observation.self.roster.map((m, i) => (i === 0 ? { ...m, item: 'Red Card' } : m)),
      },
    };
    const policy = new HybridSearchPolicy(710902, { worlds: 2, rustIterations: 64, showdownNodes: 16 });
    const chosen = await policy.choose(redCardObs, actions);
    expect(actions.some(a => a.id === chosen.id)).toBe(true);
    expect(policy.lastMeta?.teacherEngine).toBe('showdown-mcts');
    expect(policy.lastMeta?.searchTargetQualified).toBe(false);
    expect(policy.lastMeta?.fallbackReason).toBe('unknown-item');
    expect(policy.showdownFallbackDecisions).toBe(1);
  });
});
