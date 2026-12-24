import { describe, expect, it } from 'vitest';
import { PlayerView } from '../src/engine/state.js';
import { baseSpeciesKey, dedupeRoster } from '../src/data/roster.js';
import {
  ENTITY_DIM,
  encodeShowdownObservation,
} from '../src/policies/gen5-entity-features.js';
import type { LegalAction, Observation } from '../src/engine/types.js';

describe('dedupeRoster', () => {
  it('replaces preview phantom with fainted nicknamed switch-in even when no moves were revealed', () => {
    const view = new PlayerView('p1');
    view.apply('|poke|p2|Great Tusk|');
    view.apply('|poke|p2|Gholdengo|');
    view.apply('|switch|p2a: Donphan2|Great Tusk|100/100');
    view.apply('|-damage|p2a: Donphan2|0 fnt');
    view.apply('|faint|p2a: Donphan2');
    view.apply('|switch|p2a: Gholdengo|Gholdengo|100/100');

    const raw = view.snapshot('p2');
    // PlayerView now re-keys preview phantoms at the source (no duplicate entry)
    expect(raw.length).toBe(2);
    const deduped = dedupeRoster(raw);
    expect(deduped.length).toBe(2);

    const tusk = deduped.find(m => m.species === 'Great Tusk')!;
    expect(tusk).toBeDefined();
    expect(tusk.fainted).toBe(true);
    expect(tusk.hpPercent).toBe(0);
    expect(tusk.active).toBe(false);

    const ghold = deduped.find(m => m.species === 'Gholdengo')!;
    expect(ghold.active).toBe(true);
    expect(ghold.fainted).toBe(false);
  });

  it('merges regional/forme preview phantom with real switch-in and preserves HP, status, and revealed moves', () => {
    const view = new PlayerView('p1');
    view.apply('|poke|p2|Rotom-Heat|');
    view.apply('|poke|p2|Braviary-Hisui, M|');
    view.apply('|poke|p2|Ogerpon-*, F|');
    view.apply('|switch|p2a: Rotom|Rotom-Heat|100/100');
    view.apply('|-status|p2a: Rotom|brn');
    view.apply('|-damage|p2a: Rotom|42/100 brn');
    view.apply('|move|p2a: Rotom|Volt Switch|p1a: Landorus');
    view.apply('|switch|p2a: Ogerpon|Ogerpon-Wellspring, F|100/100');

    const deduped = dedupeRoster(view.snapshot('p2'));
    expect(deduped.length).toBe(3);

    const rotom = deduped.find(m => baseSpeciesKey(m.species) === 'rotom')!;
    expect(rotom.species).toBe('Rotom-Heat');
    expect(rotom.hpPercent).toBe(42);
    expect(rotom.status).toBe('brn');
    expect(rotom.active).toBe(false);
    expect(rotom.revealedMoves).toContain('voltswitch');

    const ogerpon = deduped.find(m => baseSpeciesKey(m.species) === 'ogerpon')!;
    expect(ogerpon.species).toBe('Ogerpon-Wellspring');
    expect(ogerpon.active).toBe(true);
  });

  it('does not collapse hyphenated distinct species like Chi-Yu, Chien-Pao, Ting-Lu, Wo-Chien', () => {
    expect(baseSpeciesKey('Chi-Yu')).toBe('chiyu');
    expect(baseSpeciesKey('Chien-Pao')).toBe('chienpao');
    expect(baseSpeciesKey('Ting-Lu')).toBe('tinglu');
    expect(baseSpeciesKey('Wo-Chien')).toBe('wochien');
    expect(baseSpeciesKey('Iron Valiant')).toBe('ironvaliant');
    expect(baseSpeciesKey('Iron Moth')).toBe('ironmoth');
  });

  it('encodeShowdownObservation keeps exactly 1 active own mon when PlayerView has >6 entries from forme phantoms', () => {
    const view = new PlayerView('p2');
    for (const sp of ['Braviary-Hisui', 'Rotom-Heat', 'Dragapult', 'Raichu-Alola', 'Espeon', 'Whimsicott']) {
      view.apply(`|poke|p2|${sp}|`);
    }
    view.apply('|poke|p1|Great Tusk|');
    view.apply('|switch|p1a: Great Tusk|Great Tusk|100/100');
    view.apply('|switch|p2a: Rotom|Rotom-Heat|65/100');

    const obs: Observation = view.observe({
      battleId: 'test-1',
      format: 'gen9ou',
      requestType: 'move',
      request: {
        active: [{ moves: [{ move: 'Overheat', id: 'overheat', pp: 8, maxpp: 8, target: 'normal' }] }],
        side: {
          name: 'P2',
          id: 'p2',
          pokemon: [
            { ident: 'p2: Rotom', details: 'Rotom-Heat', condition: '200/304', active: true, moves: ['overheat'], item: 'heavydutyboots', ability: 'levitate' },
            { ident: 'p2: Braviary', details: 'Braviary-Hisui', condition: '361/361', active: false, moves: ['esperwing'], item: 'choicespecs', ability: 'tintedlens' },
            { ident: 'p2: Dragapult', details: 'Dragapult', condition: '317/317', active: false, moves: ['shadowball'], item: 'choicespecs', ability: 'infiltrator' },
            { ident: 'p2: Raichu', details: 'Raichu-Alola', condition: '261/261', active: false, moves: ['thunderbolt'], item: 'lifeorb', ability: 'surgesurfer' },
            { ident: 'p2: Espeon', details: 'Espeon', condition: '271/271', active: false, moves: ['psychic'], item: 'lightclay', ability: 'magicbounce' },
            { ident: 'p2: Whimsicott', details: 'Whimsicott', condition: '0 fnt', active: false, moves: ['moonblast'], item: 'focussash', ability: 'prankster' },
          ],
        },
      },
    });

    // PlayerView now re-keys forme preview phantoms at the source (exactly 6 entries)
    expect(obs.self.roster.length).toBe(6);

    const legal: LegalAction[] = [{ id: 'move:1', kind: 'move', choice: 'move 1', label: 'Overheat', moveId: 'overheat' }];
    const enc = encodeShowdownObservation(obs, legal);

    let activeCount = 0;
    let aliveCount = 0;
    let presentCount = 0;
    for (let i = 0; i < 6; i++) {
      const off = i * ENTITY_DIM;
      if (enc.entities[off]! > 0.5) presentCount++;
      if (enc.entities[off + 2]! > 0.5) activeCount++;
      if (enc.entities[off + 3]! > 0.5) aliveCount++;
    }
    expect(presentCount).toBe(6);
    expect(activeCount).toBe(1);
    expect(aliveCount).toBe(5); // Whimsicott is fainted
  });
});
