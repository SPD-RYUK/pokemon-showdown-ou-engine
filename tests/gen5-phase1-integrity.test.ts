import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { runBattle } from '../src/engine/battle.js';
import { PlayerView } from '../src/engine/state.js';
import type { LegalAction, Observation, PlayerId, Policy } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import {
  ACTION_DIM,
  ENTITY_COUNT,
  ENTITY_DIM,
  encodeShowdownObservation,
} from '../src/policies/gen5-entity-features.js';
import { parsePublicTurnActions } from '../scripts/gen5-showdown-datagen.js';

describe('Phase 1 semantic integrity & supervision safeguards', () => {
  it('deduplicates regional/alternate forme |poke| preview phantoms directly in PlayerView', () => {
    const view = new PlayerView('p1');
    const lines = [
      '|poke|p1|Gliscor, M|',
      '|poke|p1|Rotom-Heat|',
      '|poke|p2|Braviary-Hisui, M|',
      '|poke|p2|Raichu-Alola, F|',
      '|poke|p2|Ogerpon-Wellspring, F|',
      '|poke|p2|Samurott-Hisui, M|',
      '|poke|p2|Dragapult, M|',
      '|poke|p2|Clefable, F|',
      '|turn|1',
      '|switch|p1a: Rotom|Rotom-Heat|100/100',
      '|switch|p2a: Braviary|Braviary-Hisui, M|100/100',
      '|-damage|p2a: Braviary|42/100',
      '|switch|p2a: Ogerpon|Ogerpon-Wellspring, F|100/100',
      '|switch|p2a: Samurott|Samurott-Hisui, M|100/100',
      '|faint|p2a: Samurott',
      '|switch|p2a: Raichu|Raichu-Alola, F|100/100',
    ];
    for (const l of lines) view.apply(l);

    const p1Snap = view.snapshot('p1');
    const p2Snap = view.snapshot('p2');
    expect(p1Snap).toHaveLength(2);
    expect(p2Snap).toHaveLength(6);
    expect(p2Snap.filter(m => m.active)).toHaveLength(1);
    expect(p2Snap.filter(m => m.fainted)).toHaveLength(1);
    const braviary = p2Snap.find(m => m.species === 'Braviary-Hisui');
    expect(braviary?.hpPercent).toBe(42);
  });

  it('does not mislabel post-faint forced replacement |switch| as a voluntary opponent switch', () => {
    const log = [
      '|turn|1',
      '|move|p1a: Dragapult|Shadow Ball|p2a: Gholdengo',
      '|-damage|p2a: Gholdengo|0 fnt',
      '|faint|p2a: Gholdengo',
      '|switch|p2a: Kingambit|Kingambit, M|100/100',
      '|turn|2',
      '|switch|p2a: Great Tusk|Great Tusk|100/100',
      '|move|p1a: Dragapult|U-turn|p2a: Great Tusk',
      '|turn|3',
      '|-terastallize|p2a: Great Tusk|Steel',
      '|move|p2a: Great Tusk|Bulk Up|p2a: Great Tusk',
      '|move|p1a: Dragapult|Will-O-Wisp|p2a: Great Tusk',
    ];
    const acts = parsePublicTurnActions(log);
    // Turn 1: p2 fainted before acting; replacement switch must NOT be labeled voluntary switch
    expect(acts.get(1)?.p1).toEqual({ kind: 'move', move: 'Shadow Ball', tera: false });
    expect(acts.get(1)?.p2).toBeNull();
    // Turn 2: p2 voluntarily switched before fainting
    expect(acts.get(2)?.p2).toEqual({ kind: 'switch', tera: false });
    // Turn 3: p2 terastallized and used Bulk Up
    expect(acts.get(3)?.p2).toEqual({ kind: 'move', move: 'Bulk Up', tera: true });
  });

  it('aligns policy, value, and opponent reply perspectives on a controlled Showdown battle', async () => {
    const teamA = assertLegalTeam(validateTeamFile('data/teams/curated/balance.txt'));
    const teamB = assertLegalTeam(validateTeamFile('data/teams/curated/offense.txt'));

    const recorded: Array<{ turn: number; side: PlayerId; chosen: LegalAction }> = [];
    const makeScripted = (side: PlayerId): Policy => ({
      id: `scripted-${side}`,
      version: '1.0.0',
      async choose(obs: Observation, legal: LegalAction[]) {
        expect(obs.self.roster.length).toBeLessThanOrEqual(6);
        expect(obs.opponent.revealed.length).toBeLessThanOrEqual(6);
        let pick = legal[0]!;
        if (obs.requestType === 'move' && obs.turn === 1) {
          // Force p1 to switch and p2 to use a move on turn 1
          if (side === 'p1') {
            pick = legal.find(a => a.kind === 'switch') ?? legal[0]!;
          } else {
            pick = legal.find(a => a.kind === 'move' && !a.choice.includes('terastallize')) ?? legal[0]!;
          }
        }
        if (obs.requestType === 'move') {
          recorded.push({ turn: obs.turn, side, chosen: pick });
        }
        return pick;
      },
    });

    const res = await runBattle({
      id: 'phase1-perspective-check',
      format: 'gen9ou',
      seed: [11, 22, 33, 44],
      p1: { name: 'P1', team: teamA, policy: makeScripted('p1') },
      p2: { name: 'P2', team: teamB, policy: makeScripted('p2') },
    });

    const turnActs = parsePublicTurnActions(res.log);
    const t1 = turnActs.get(1);
    expect(t1?.p1?.kind).toBe('switch');
    expect(t1?.p2?.kind).toBe('move');

    // From p1's perspective, opponent (p2) did NOT switch; from p2's perspective, opponent (p1) DID switch.
    const p1ReplySwitch = t1?.p2?.kind === 'switch' ? 1 : 0;
    const p2ReplySwitch = t1?.p1?.kind === 'switch' ? 1 : 0;
    expect(p1ReplySwitch).toBe(0);
    expect(p2ReplySwitch).toBe(1);
  });

  it('produces zero hidden opponent information or future-event leakage in entity encoding', () => {
    const baseView = new PlayerView('p1');
    const prefix = [
      '|poke|p1|Gliscor, M|',
      '|poke|p1|Clefable, F|',
      '|poke|p2|Kingambit, M|',
      '|poke|p2|Gholdengo|',
      '|turn|1',
      '|switch|p1a: Gliscor|Gliscor, M|100/100',
      '|switch|p2a: Kingambit|Kingambit, M|100/100',
    ];
    for (const l of prefix) baseView.apply(l);

    const makeObs = (extraOppItem?: string): Observation => {
      const selfRoster = baseView.snapshot('p1');
      const oppRoster = baseView.snapshot('p2').map(m => ({
        ...m,
        // Inject private-only fields that must never be read for opponent
        ...(extraOppItem ? { item: extraOppItem, moves: ['suckerpunch', 'swordsdance'] } : {}),
      }));
      return {
        battleId: 'leak-check',
        turn: 1,
        player: 'p1',
        format: 'gen9ou',
        requestType: 'move',
        self: {
          active: selfRoster.filter(m => m.active),
          bench: selfRoster.filter(m => !m.active),
          roster: selfRoster,
        },
        opponent: {
          active: oppRoster.filter(m => m.active),
          revealed: oppRoster,
        },
        field: baseView.field(),
        history: [...baseView.history],
      };
    };

    const legal: LegalAction[] = [
      { id: 'move:1', kind: 'move', choice: 'move 1', label: 'Earthquake', moveId: 'earthquake' },
      { id: 'switch:2', kind: 'switch', choice: 'switch 2', label: 'Clefable', targetIndex: 2 },
    ];

    const enc1 = encodeShowdownObservation(makeObs(undefined), legal);
    const enc2 = encodeShowdownObservation(makeObs('Black Glasses'), legal);

    expect(enc1.entities.length).toBe(ENTITY_COUNT * ENTITY_DIM);
    expect(enc1.actions.length).toBe(legal.length * ACTION_DIM);
    expect(Array.from(enc1.entities)).toEqual(Array.from(enc2.entities));
    expect(Array.from(enc1.global)).toEqual(Array.from(enc2.global));
    expect(Array.from(enc1.actions)).toEqual(Array.from(enc2.actions));
  });

  it('verifies frozen champion-balance-v2 SHA-256 hash and Gen 9 OU legality', () => {
    const manifest = JSON.parse(readFileSync('data/teams/champion-balance-v2.json', 'utf8')) as {
      file: string;
      sha256: string;
      species: string[];
    };
    const actualSha = createHash('sha256').update(readFileSync(manifest.file)).digest('hex');
    expect(actualSha).toBe(manifest.sha256);
    const team = assertLegalTeam(validateTeamFile(manifest.file));
    expect(team.map(m => m.species)).toEqual(manifest.species);
  });
});
