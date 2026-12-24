import type { UsagePrior } from '../data/usage.js';
import Showdown from 'pokemon-showdown';
import type { LegalAction, Observation, ObservedPokemon, Policy } from '../engine/types.js';
import { Prng } from '../engine/prng.js';
import { estimateMoveDamage } from './damage.js';
import { requestOrder } from './request-order.js';
import { SIMULATOR_SEARCH_PRIOR, SETUP_MOVE_IDS } from './search.js';
import { SetupAwareSimulatorSearchPolicy } from './setup-search.js';

const id = (s = '') => s.toLowerCase().replace(/[^a-z0-9]/g, '');
const setup = new Set([
  ...SETUP_MOVE_IDS,
  'bellydrum',
  'irondefense',
  'agility',
  'tidyup',
  'growth',
  'shiftgear',
]);
const boosts = (m: ObservedPokemon) =>
  Math.max(0, ...['atk', 'spa', 'spe', 'def', 'spd'].map((k) => m.boosts[k] ?? 0));

// Heuristic urgency, not a calibrated probability. Use the dated prior only
// while at least one move is unknown. No sampled private set enters this score.
export function setupRisk(foe: ObservedPokemon) {
  if (boosts(foe) > 0 || foe.revealedMoves.some((m) => setup.has(id(m)))) return 1;
  if (foe.revealedMoves.length >= 4) return 0;
  const moves = (SIMULATOR_SEARCH_PRIOR as UsagePrior)?.[id(foe.species)]?.moves ?? {};
  return Math.min(
    0.85,
    5 * Object.entries(moves).reduce((n, [m, p]) => n + (setup.has(id(m)) ? Number(p) : 0), 0),
  );
}
function publicFoe(m: ObservedPokemon): ObservedPokemon {
  return {
    ident: m.ident,
    species: m.species,
    level: m.level,
    gender: m.gender,
    hpPercent: m.hpPercent,
    hpText: m.hpText,
    status: m.status,
    boosts: m.boosts,
    fainted: m.fainted,
    active: m.active,
    revealedMoves: m.revealedMoves,
    terastallized: m.terastallized,
    teraType: m.terastallized ? m.teraType : undefined,
  };
}
export function leadChoice(obs: Observation, actions: LegalAction[]) {
  const candidates = actions.filter((a) => a.kind === 'team');
  const foes = obs.opponent.revealed.map(publicFoe);
  const rank = (a: LegalAction) => {
    const mon = obs.self.roster.find((m) => m.requestSlot === a.targetIndex);
    if (!mon) return -Infinity;
    const coverage = foes.map((defender) =>
      Math.max(
        0,
        ...(mon.moves ?? []).map((moveId) =>
          Math.min(100, estimateMoveDamage({ attacker: mon, defender, moveId, field: obs.field }).percent),
        ),
      ),
    );
    return (mon.stats?.spe ?? 0) / 4 + coverage.reduce((s, x) => s + x, 0) / Math.max(foes.length, 1);
  };
  return candidates.sort((a, b) => rank(b) - rank(a) || a.id.localeCompare(b.id))[0];
}
export function responseBonus(obs: Observation, a: LegalAction) {
  const actor = obs.self.active[0],
    raw = obs.opponent.active[0];
  if (!actor || !raw || a.kind !== 'move') return 0;
  const foe = publicFoe(raw),
    risk = setupRisk(foe),
    key = id(a.moveId);
  const move = Showdown.Dex.moves.get(key);
  const cost = a.tera ? 12 : 0;
  if ((move.heal || (move.flags.heal && move.category === 'Status')) && actor.hpPercent >= 95)
    return -130 - cost;
  if (move.stallingMove) return -risk * 85 - cost;
  if (!risk) return -cost;
  const boosted = boosts(foe) > 0;
  const other = obs.opponent.revealed.some((m) => !m.fainted && !m.active);
  const immune =
    id(raw.revealedAbility) === 'goodasgold' || (!raw.revealedAbility && id(raw.species) === 'gholdengo');
  if (key === 'haze') return (boosted ? 85 : -15) * risk - cost;
  if (
    ['whirlwind', 'roar', 'dragontail', 'circlethrow'].includes(key) &&
    other &&
    (!immune || move.category !== 'Status')
  )
    return risk * (boosted ? 90 : 24) - cost;
  if (key === 'taunt' || key === 'encore') {
    if (immune) return -120;
    const previous = obs.history
      .slice()
      .reverse()
      .find((l) => l.startsWith('|move|' + (obs.player === 'p1' ? 'p2' : 'p1') + 'a:'));
    if (key === 'encore' && !setup.has(id(previous?.split('|')[3]))) return -50;
    return risk * (key === 'encore' ? 95 : 45) - cost;
  }
  if (move.category === 'Status') return -12 * risk - cost;
  const d = estimateMoveDamage({
    attacker: actor,
    defender: foe,
    moveId: key,
    field: obs.field,
    tera: a.tera,
  });
  return (
    risk * (Math.min(foe.hpPercent, d.percent) * 0.85 + 40 * d.koProb + (key === 'knockoff' ? 18 : 0)) - cost
  );
}

export class Defence implements Policy {
  readonly id = 'setup-defence';
  readonly version = '1.0.0';
  private readonly base: SetupAwareSimulatorSearchPolicy;
  get lastSource() {
    return this.base.lastSource;
  }
  constructor(
    seed: number,
    readonly changeLead = true,
  ) {
    this.base = new SetupAwareSimulatorSearchPolicy(new Prng(seed));
  }
  choose(view: Observation, legal: LegalAction[]) {
    const obs = requestOrder(view);
    const trace = this.base.explain(obs, legal);
    if (obs.requestType === 'team' && this.changeLead) return leadChoice(obs, legal) ?? trace.chosen;
    if (obs.requestType !== 'move') return trace.chosen;
    let best = trace.chosen,
      high = -Infinity;
    for (const row of trace.actions) {
      if (row.score === null) continue;
      const score = row.score + responseBonus(obs, row.action);
      if (score > high || (score === high && row.action.id === trace.chosen.id)) {
        high = score;
        best = row.action;
      }
    }
    return best;
  }
}
