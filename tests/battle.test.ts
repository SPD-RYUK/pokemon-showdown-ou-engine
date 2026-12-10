import { describe, expect, it } from 'vitest';
import { runBattle } from '../src/engine/battle.js';
import { validateTeamFile, type Team } from '../src/engine/validate.js';
import type { BattleConfig, LegalAction, Observation, Policy } from '../src/engine/types.js';
import { randomLegal } from '../src/policies/random-legal.js';

const team = (path: string): Team => {
  const validation = validateTeamFile(path);
  if (!validation.legal) throw new Error(validation.problems.join('\n'));
  return validation.team;
};

const offense = () => team('data/teams/curated/offense.txt');
const balance = () => team('data/teams/curated/balance.txt');

function battle(id = 'test-battle', p1Policy?: Policy, p2Policy?: Policy): BattleConfig {
  return {
    id,
    format: 'gen9ou',
    seed: [1, 2, 3, 4],
    p1: { name: 'Alpha', team: offense(), policy: p1Policy ?? randomLegal.create(11) },
    p2: { name: 'Bravo', team: balance(), policy: p2Policy ?? randomLegal.create(22) },
  };
}

const summary = (result: Awaited<ReturnType<typeof runBattle>>) => ({
  winner: result.winner,
  turns: result.turns,
  choices: result.choices,
});

describe('runBattle', () => {
  it('finishes a full battle and records every accepted choice', async () => {
    const result = await runBattle(battle());

    expect(result.winner).not.toBeNull();
    expect(result.turns).toBeGreaterThan(0);
    expect(result.choices.p1.length).toBeGreaterThan(0);
    expect(result.choices.p2.length).toBeGreaterThan(0);
    expect(result.choices.p1[0]!.requestType).toBe('team');
    expect(result.rejected.p1).toEqual([]);
    expect(result.rejected.p2).toEqual([]);
    expect(result.log.some(line => line.startsWith('|win|'))).toBe(true);
  });

  it('is fully deterministic: same seeds and policies reproduce winner, turns and choices', async () => {
    const first = await runBattle(battle('repeat-a'));
    const second = await runBattle(battle('repeat-b'));

    expect(summary(second)).toEqual(summary(first));
  });

  it('never exposes hidden opponent information to a policy', async () => {
    const observations: Observation[] = [];
    const spy = (inner: Policy): Policy => ({
      id: 'spy',
      version: '1',
      choose(observation, actions) {
        observations.push(structuredClone(observation));
        return inner.choose(observation, actions);
      },
    });
    const result = await runBattle(battle('hidden-info', spy(randomLegal.create(11)), spy(randomLegal.create(22))));

    expect(observations.length).toBeGreaterThan(0);
    const moveIds = (side: 'p1' | 'p2') =>
      new Set(
        result.log
          .filter(line => line.startsWith(`|move|${side}a:`))
          .map(line => (line.split('|')[3] ?? '').toLowerCase().replace(/[^a-z0-9]/g, '')),
      );
    for (const observation of observations) {
      const opponentSide = observation.player === 'p1' ? 'p2' : 'p1';
      const opponentMoveIds = moveIds(opponentSide);
      for (const mon of observation.opponent.revealed) {
        expect(mon.item).toBeUndefined();
        expect(mon.moves).toBeUndefined();
        expect(mon.ability).toBeUndefined();
        expect(mon.stats).toBeUndefined();
        for (const move of mon.revealedMoves) {
          expect(opponentMoveIds.has(move)).toBe(true);
        }
      }
    }
    // Only the observing player's own team carries private set data.
    expect(observations.some(obs => obs.self.bench.concat(obs.self.active).some(mon => mon.moves))).toBe(true);
  });

  it('uses Terastallization when the policy prefers it', async () => {
    const teraFirst: Policy = {
      id: 'tera-first',
      version: '1',
      choose(_observation, actions: LegalAction[]) {
        return actions.find(action => action.tera) ?? actions[0]!;
      },
    };
    const result = await runBattle(battle('tera', teraFirst, randomLegal.create(22)));

    expect(result.log.some(line => line.startsWith('|-terastallize|'))).toBe(true);
    expect(result.choices.p1.some(choice => choice.choice.includes('terastallize'))).toBe(true);
  });

  it('keeps a replayable public log with no request payloads', async () => {
    const result = await runBattle(battle('log'));

    expect(result.log.length).toBeGreaterThan(10);
    expect(result.log.some(line => line.startsWith('|request|'))).toBe(false);
    expect(result.log.some(line => line.startsWith('|poke|p1|'))).toBe(true);
  });
});
