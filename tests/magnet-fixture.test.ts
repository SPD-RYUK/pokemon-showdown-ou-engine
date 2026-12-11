import { describe, expect, it } from 'vitest';
import { finalTurnFromLog, playbackBattle, runBattle } from '../src/engine/battle.js';
import type { BattleResult, LegalAction, Observation, Policy } from '../src/engine/types.js';
import { validateTeamText } from '../src/engine/validate.js';
import { estimatedMaxHp, estimateMoveDamage } from '../src/policies/damage.js';

const CORVIKNIGHT_TEAM = `
Corviknight @ Leftovers
Ability: Pressure
Tera Type: Flying
Impish Nature
- Brave Bird

Garchomp @ Leftovers
Ability: Rough Skin
Tera Type: Ground
Jolly Nature
- Earthquake
`;

const MAGNEZONE_TEAM = `
Magnezone @ Leftovers
Ability: Magnet Pull
Tera Type: Electric
Modest Nature
- Thunderbolt
`;

const team = (text: string) => validateTeamText(text).team;

interface FixtureRun {
  result: BattleResult;
  p1Observations: Observation[];
}

async function runMagnetFixture(): Promise<FixtureRun> {
  const observations: Observation[] = [];
  let attemptedTrapSwitch = false;
  const p1: Policy = {
    id: 'magnet-script',
    version: '1',
    choose(observation, actions: LegalAction[]) {
      observations.push(structuredClone(observation));
      if (observation.requestType === 'team') return actions[0]!;
      if (observation.requestType === 'move' && !attemptedTrapSwitch) {
        attemptedTrapSwitch = true;
        return actions.find(action => action.id === 'switch:2') ?? actions[0]!;
      }
      return actions[0]!;
    },
  };
  const p2: Policy = {
    id: 'magnet-attacker',
    version: '1',
    choose(_observation, actions: LegalAction[]) {
      return actions[0]!;
    },
  };
  const result = await runBattle({
    id: 'magnet-pull-fixture',
    format: 'gen9ou',
    seed: [11, 22, 33, 44],
    p1: { name: 'Alpha', team: team(CORVIKNIGHT_TEAM), policy: p1 },
    p2: { name: 'Bravo', team: team(MAGNEZONE_TEAM), policy: p2 },
  });
  return { result, p1Observations: observations };
}

describe('Magnet Pull correction fixture (seed 11,22,33,44)', () => {
  it('submits exactly one accepted turn-one move after the trapped-switch correction', async () => {
    const { result } = await runMagnetFixture();

    expect(result.winner).not.toBeNull();
    expect(result.turns).toBe(finalTurnFromLog(result.log));
    expect(result.rejected.p1).toHaveLength(1);
    expect(result.rejected.p1[0]!.actionId).toBe('switch:2');
    expect(result.rejected.p1[0]!.error).toMatch(/Unavailable choice|trapped/);

    const turnOneMoves = result.choices.p1.filter(choice => choice.requestType === 'move' && choice.turn === 1);
    expect(turnOneMoves).toHaveLength(1);
    expect(turnOneMoves[0]!.choice).toBe('move 1');

    // The rejected slot is eligible again on the later forced switch.
    expect(result.choices.p1.some(choice => choice.requestType === 'switch' && choice.choice === 'switch 2')).toBe(true);
  }, 120_000);

  it('feeds the accepted transcript into playbackBattle with zero issues and full consumption', async () => {
    const { result } = await runMagnetFixture();
    const played = await playbackBattle({
      id: result.id,
      format: 'gen9ou',
      seed: [11, 22, 33, 44],
      p1: { name: 'Alpha', team: team(CORVIKNIGHT_TEAM), choices: result.choices.p1 },
      p2: { name: 'Bravo', team: team(MAGNEZONE_TEAM), choices: result.choices.p2 },
    });

    expect(played.issues).toEqual([]);
    expect(played.winner).toBe(result.winner);
    expect(played.turns).toBe(result.turns);
    expect(played.consumed).toEqual({ p1: result.choices.p1.length, p2: result.choices.p2.length });
  }, 120_000);

  it('preserves exact private HP (337/337, stats without HP) in the observation and evaluator', async () => {
    const { p1Observations } = await runMagnetFixture();
    const firstMove = p1Observations.find(observation => observation.requestType === 'move')!;
    const corviknight = firstMove.self.active[0]!;

    expect(corviknight.species).toBe('Corviknight');
    expect(corviknight.hpText).toBe('337/337');
    expect(corviknight.stats?.hp).toBeUndefined();
    expect(corviknight.maxHp).toBe(337);
    expect(corviknight.hp).toBe(337);
    expect(estimatedMaxHp(corviknight)).toBe(337);
  }, 120_000);

  it('keeps the exact numerator after Brave Bird recoil damage', async () => {
    const { p1Observations } = await runMagnetFixture();
    const damaged = p1Observations
      .map(observation => observation.self.active[0])
      .find(mon => mon?.species === 'Corviknight' && mon.maxHp === 337 && (mon.hp ?? 337) < 337);

    expect(damaged).toBeDefined();
    const [numerator] = damaged!.hpText.split('/');
    expect(damaged!.hp).toBe(Number(numerator));
    expect(damaged!.hp).toBeLessThan(337);
  }, 120_000);
});
