/**
 * Build and validate `data/teams/confirmation-opponents-v1.json`:
 *   9 genuinely competitive, archetype-faithful Gen 9 OU opponent teams
 *   (1 per archetype across all 9 major archetypes) strictly legal under
 *   pinned `pokemon-showdown@0.11.11` and strictly disjoint (<= 3/6 species
 *   overlap) from:
 *     - `data/teams/rl-opponents-v1.json` (27 training opponents)
 *     - `data/teams/fixtures/gen5-transfer-*.txt` (6 untouched final live-readiness fixtures)
 *     - dev-screen fixtures (`gen5-{hazards,pressure,rain,screens}.txt`, `curated/{offense,stall}.txt`)
 *     - `data/teams/champion-balance-v2.txt` (permanent pilot team)
 *
 * Usage:
 *   node --max-old-space-size=512 --import tsx scripts/build-confirmation-pool.ts
 */
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { assertLegalTeam, validateTeamFile, validateTeamText } from '../src/engine/validate.js';

interface TeamSpec {
  name: string;
  archetype:
    | 'balance'
    | 'bulky-offense'
    | 'hyper-offense'
    | 'stall'
    | 'hazard-stack'
    | 'rain'
    | 'sun'
    | 'sand'
    | 'dual-screens';
  source: string;
  exportText: string;
}

const toId = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, '');

const CONFIRMATION_TEAMS: TeamSpec[] = [
  {
    name: 'confirm-balance-hydrapple-zapdos',
    archetype: 'balance',
    source: 'Independent Competitive Gen 9 OU Hydrapple + Zapdos + Garganacl + Cinderace Balance',
    exportText: `Hydrapple @ Heavy-Duty Boots
Ability: Regenerator
Tera Type: Steel
EVs: 248 HP / 244 Def / 16 SpA
Bold Nature
IVs: 0 Atk
- Fickle Beam
- Giga Drain
- Earth Power
- Nasty Plot

Zapdos @ Heavy-Duty Boots
Ability: Static
Tera Type: Steel
EVs: 248 HP / 244 Def / 16 Spe
Bold Nature
IVs: 0 Atk
- Hurricane
- Volt Switch
- Roost
- Heat Wave

Garganacl @ Leftovers
Ability: Purifying Salt
Tera Type: Fairy
EVs: 252 HP / 52 Def / 204 SpD
Careful Nature
- Salt Cure
- Stealth Rock
- Protect
- Recover

Cinderace @ Heavy-Duty Boots
Ability: Libero
Tera Type: Fire
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Pyro Ball
- U-turn
- Court Change
- Will-O-Wisp

Clefable @ Leftovers
Ability: Magic Guard
Tera Type: Water
EVs: 252 HP / 196 Def / 60 SpD
Bold Nature
IVs: 0 Atk
- Moonblast
- Knock Off
- Moonlight
- Thunder Wave

Darkrai @ Choice Scarf
Ability: Bad Dreams
Tera Type: Poison
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Dark Pulse
- Ice Beam
- Sludge Bomb
- Trick`,
  },
  {
    name: 'confirm-bo-rillaboom-latios',
    archetype: 'bulky-offense',
    source: 'Independent Competitive Gen 9 OU Grassy Terrain Rillaboom + Latios + Heatran + Iron Valiant BO',
    exportText: `Rillaboom @ Choice Band
Ability: Grassy Surge
Tera Type: Grass
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Grassy Glide
- Wood Hammer
- U-turn
- Knock Off

Heatran @ Air Balloon
Ability: Flash Fire
Tera Type: Grass
EVs: 252 HP / 200 SpD / 56 Spe
Calm Nature
IVs: 0 Atk
- Magma Storm
- Earth Power
- Stealth Rock
- Taunt

Latios @ Soul Dew
Ability: Levitate
Tera Type: Steel
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Luster Purge
- Draco Meteor
- Aura Sphere
- Recover

Iron Valiant @ Booster Energy
Ability: Quark Drive
Tera Type: Ghost
EVs: 4 Atk / 252 SpA / 252 Spe
Naive Nature
- Moonblast
- Close Combat
- Knock Off
- Encore

Corviknight @ Rocky Helmet
Ability: Pressure
Tera Type: Dragon
EVs: 248 HP / 252 Def / 8 SpD
Impish Nature
- Brave Bird
- Body Press
- U-turn
- Roost

Weavile @ Heavy-Duty Boots
Ability: Pressure
Tera Type: Ice
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Triple Axel
- Knock Off
- Ice Shard
- Swords Dance`,
  },
  {
    name: 'confirm-ho-araquanid-webs',
    archetype: 'hyper-offense',
    source: 'Independent Competitive Gen 9 OU Araquanid Sticky Web + Enamorus + Ogerpon-Cornerstone + Scizor HO',
    exportText: `Araquanid @ Custap Berry
Ability: Water Bubble
Tera Type: Ghost
EVs: 252 HP / 252 Atk / 4 SpD
Adamant Nature
- Sticky Web
- Liquidation
- Endeavor
- Mirror Coat

Ogerpon-Cornerstone @ Cornerstone Mask
Ability: Sturdy
Tera Type: Rock
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Swords Dance
- Ivy Cudgel
- Power Whip
- Superpower

Enamorus @ Heavy-Duty Boots
Ability: Contrary
Tera Type: Stellar
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Moonblast
- Earth Power
- Mystical Fire
- Calm Mind

Scizor @ Life Orb
Ability: Technician
Tera Type: Steel
EVs: 40 HP / 252 Atk / 216 Spe
Adamant Nature
- Swords Dance
- Bullet Punch
- Close Combat
- Knock Off

Iron Moth @ Booster Energy
Ability: Quark Drive
Tera Type: Grass
EVs: 124 Def / 132 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Fiery Dance
- Sludge Wave
- Energy Ball
- Dazzling Gleam

Meowscarada @ Choice Band
Ability: Protean
Tera Type: Grass
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Flower Trick
- Knock Off
- U-turn
- Triple Axel`,
  },
  {
    name: 'confirm-stall-skeledirge-quagsire',
    archetype: 'stall',
    source: 'Independent Competitive Gen 9 OU Skeledirge + Quagsire + Blissey + Mandibuzz + Weezing-Galar Stall',
    exportText: `Skeledirge @ Heavy-Duty Boots
Ability: Unaware
Tera Type: Fairy
EVs: 248 HP / 252 Def / 8 SpD
Bold Nature
IVs: 0 Atk
- Torch Song
- Hex
- Will-O-Wisp
- Slack Off

Quagsire @ Heavy-Duty Boots
Ability: Unaware
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Earthquake
- Toxic
- Spikes
- Recover

Blissey @ Heavy-Duty Boots
Ability: Natural Cure
Tera Type: Dark
EVs: 4 HP / 252 Def / 252 SpD
Calm Nature
IVs: 0 Atk
- Seismic Toss
- Soft-Boiled
- Stealth Rock
- Shadow Ball

Mandibuzz @ Heavy-Duty Boots
Ability: Overcoat
Tera Type: Steel
EVs: 248 HP / 244 Def / 16 Spe
Impish Nature
- Foul Play
- Knock Off
- Defog
- Roost

Weezing-Galar @ Heavy-Duty Boots
Ability: Neutralizing Gas
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
IVs: 0 Atk
- Strange Steam
- Toxic Spikes
- Will-O-Wisp
- Pain Split

Alomomola @ Heavy-Duty Boots
Ability: Regenerator
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Relaxed Nature
IVs: 0 Spe
- Flip Turn
- Wish
- Protect
- Scald`,
  },
  {
    name: 'confirm-hazards-skarm-sinistcha',
    archetype: 'hazard-stack',
    source: 'Independent Competitive Gen 9 OU Skarmory + Clodsire + Sinistcha + Kyurem + Cinderace Hazard Stack',
    exportText: `Skarmory @ Rocky Helmet
Ability: Sturdy
Tera Type: Dragon
EVs: 252 HP / 160 Def / 96 Spe
Impish Nature
- Spikes
- Body Press
- Iron Defense
- Roost

Clodsire @ Heavy-Duty Boots
Ability: Water Absorb
Tera Type: Steel
EVs: 248 HP / 8 Def / 252 SpD
Careful Nature
- Stealth Rock
- Earthquake
- Toxic
- Recover

Sinistcha @ Heavy-Duty Boots
Ability: Hospitality
Tera Type: Poison
EVs: 252 HP / 160 Def / 96 Spe
Bold Nature
IVs: 0 Atk
- Matcha Gotcha
- Hex
- Calm Mind
- Strength Sap

Kyurem @ Choice Specs
Ability: Pressure
Tera Type: Ice
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Ice Beam
- Freeze-Dry
- Draco Meteor
- Earth Power

Pecharunt @ Heavy-Duty Boots
Ability: Poison Puppeteer
Tera Type: Dark
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
IVs: 0 Atk
- Malignant Chain
- Shadow Ball
- Parting Shot
- Recover

Weavile @ Heavy-Duty Boots
Ability: Pressure
Tera Type: Dark
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Knock Off
- Triple Axel
- Ice Shard
- Low Kick`,
  },
  {
    name: 'confirm-rain-politoed-keldeo',
    archetype: 'rain',
    source: 'Independent Competitive Gen 9 OU Politoed + Barraskewda + Keldeo + Archaludon-free Zapdos + Ferrothorn-free Iron Treads Rain',
    exportText: `Politoed @ Damp Rock
Ability: Drizzle
Tera Type: Steel
EVs: 248 HP / 252 Def / 8 SpD
Bold Nature
IVs: 0 Atk
- Weather Ball
- Encore
- Ice Beam
- Rest

Barraskewda @ Choice Band
Ability: Swift Swim
Tera Type: Water
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Liquidation
- Flip Turn
- Close Combat
- Aqua Jet

Keldeo @ Choice Specs
Ability: Justified
Tera Type: Water
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Surf
- Secret Sword
- Vacuum Wave
- Flip Turn

Thundurus-Therian @ Heavy-Duty Boots
Ability: Volt Absorb
Tera Type: Flying
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Thunder
- Weather Ball
- Volt Switch
- Nasty Plot

Iron Treads @ Assault Vest
Ability: Quark Drive
Tera Type: Water
EVs: 252 HP / 100 SpD / 156 Spe
Jolly Nature
- Earthquake
- Rapid Spin
- Knock Off
- Volt Switch

Scizor @ Choice Band
Ability: Technician
Tera Type: Steel
EVs: 248 HP / 252 Atk / 8 SpD
Adamant Nature
- Bullet Punch
- U-turn
- Close Combat
- Knock Off`,
  },
  {
    name: 'confirm-sun-torkoal-venusaur',
    archetype: 'sun',
    source: 'Independent Competitive Gen 9 OU Torkoal + Venusaur + Sandy Shocks + Cinderace + Lilligant-Hisui + Moltres Sun',
    exportText: `Torkoal @ Heat Rock
Ability: Drought
Tera Type: Flying
EVs: 248 HP / 248 Def / 12 SpD
Bold Nature
- Lava Plume
- Stealth Rock
- Rapid Spin
- Will-O-Wisp

Venusaur @ Life Orb
Ability: Chlorophyll
Tera Type: Fire
EVs: 252 SpA / 4 SpD / 252 Spe
Modest Nature
IVs: 0 Atk
- Growth
- Giga Drain
- Weather Ball
- Earth Power

Sandy Shocks @ Heavy-Duty Boots
Ability: Protosynthesis
Tera Type: Ice
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Earth Power
- Thunderbolt
- Power Gem
- Volt Switch

Cinderace @ Heavy-Duty Boots
Ability: Libero
Tera Type: Fire
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Pyro Ball
- U-turn
- High Jump Kick
- Sucker Punch

Lilligant-Hisui @ Life Orb
Ability: Chlorophyll
Tera Type: Fire
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Victory Dance
- Solar Blade
- Close Combat
- Triple Axel

Moltres @ Heavy-Duty Boots
Ability: Flame Body
Tera Type: Fairy
EVs: 248 HP / 248 Def / 12 Spe
Bold Nature
IVs: 0 Atk
- Flamethrower
- Scorching Sands
- Roost
- U-turn`,
  },
  {
    name: 'confirm-sand-hippo-exca-latias',
    archetype: 'sand',
    source: 'Independent Competitive Gen 9 OU Hippowdon + Excadrill + Clefable + Latias + Rotom-Wash + Heatran Sand',
    exportText: `Hippowdon @ Smooth Rock
Ability: Sand Stream
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Earthquake
- Stealth Rock
- Slack Off
- Whirlwind

Excadrill @ Air Balloon
Ability: Sand Rush
Tera Type: Ghost
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Earthquake
- Iron Head
- Rapid Spin
- Swords Dance

Rotom-Wash @ Leftovers
Ability: Levitate
Tera Type: Steel
EVs: 252 HP / 212 Def / 44 Spe
Bold Nature
IVs: 0 Atk
- Hydro Pump
- Volt Switch
- Will-O-Wisp
- Pain Split

Latios @ Choice Specs
Ability: Levitate
Tera Type: Dragon
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Draco Meteor
- Luster Purge
- Aura Sphere
- Flip Turn

Heatran @ Leftovers
Ability: Flash Fire
Tera Type: Grass
EVs: 252 HP / 232 SpD / 24 Spe
Calm Nature
IVs: 0 Atk
- Magma Storm
- Earth Power
- Taunt
- Protect

Clefable @ Leftovers
Ability: Magic Guard
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
IVs: 0 Atk
- Moonblast
- Knock Off
- Moonlight
- Calm Mind`,
  },
  {
    name: 'confirm-screens-atales-polteageist',
    archetype: 'dual-screens',
    source: 'Independent Competitive Gen 9 OU Alolan Ninetales Aurora Veil + Latias + Moltres-Galar + Polteageist + Iron Crown + Scizor Screens',
    exportText: `Ninetales-Alola @ Light Clay
Ability: Snow Warning
Tera Type: Water
EVs: 248 HP / 8 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Aurora Veil
- Freeze-Dry
- Encore
- Moonblast

Latias @ Weakness Policy
Ability: Levitate
Tera Type: Fairy
EVs: 252 HP / 128 Def / 128 Spe
Timid Nature
IVs: 0 Atk
- Calm Mind
- Agility
- Stored Power
- Draining Kiss

Moltres-Galar @ Sitrus Berry
Ability: Berserk
Tera Type: Fairy
EVs: 4 Def / 252 SpA / 252 Spe
Modest Nature
IVs: 0 Atk
- Nasty Plot
- Agility
- Fiery Wrath
- Hurricane

Polteageist @ Focus Sash
Ability: Weak Armor
Tera Type: Fighting
EVs: 4 Def / 252 SpA / 252 Spe
Modest Nature
IVs: 0 Atk
- Shell Smash
- Shadow Ball
- Stored Power
- Giga Drain

Iron Crown @ Booster Energy
Ability: Quark Drive
Tera Type: Water
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 20 Atk
- Calm Mind
- Tachyon Cutter
- Psychic Noise
- Focus Blast

Scizor @ Heavy-Duty Boots
Ability: Technician
Tera Type: Steel
EVs: 40 HP / 252 Atk / 216 Spe
Adamant Nature
- Swords Dance
- Bullet Punch
- Close Combat
- Knock Off`,
  },
];

function overlap(a: Set<string>, b: Set<string>): number {
  let c = 0;
  for (const x of a) if (b.has(x)) c++;
  return c;
}

function main() {
  // Load reference pools to guarantee strict disjointness
  const rlPool = JSON.parse(readFileSync('data/teams/rl-opponents-v1.json', 'utf8')) as {
    teams: Array<{ name: string; species: string[] }>;
  };
  const rlRefs = rlPool.teams.map(t => ({ name: `rl:${t.name}`, set: new Set(t.species.map(toId)) }));

  const transferRefs: Array<{ name: string; set: Set<string> }> = [];
  const devRefs: Array<{ name: string; set: Set<string> }> = [];
  for (const f of readdirSync('data/teams/fixtures').filter(x => x.endsWith('.txt') && x !== 'illegal.txt').sort()) {
    const mons = assertLegalTeam(validateTeamFile(join('data/teams/fixtures', f)));
    const entry = { name: `fixture:${f}`, set: new Set(mons.map(m => toId(m.species))) };
    if (f.startsWith('gen5-transfer-')) transferRefs.push(entry);
    else devRefs.push(entry);
  }
  for (const f of ['offense.txt', 'stall.txt', 'balance.txt']) {
    const mons = assertLegalTeam(validateTeamFile(join('data/teams/curated', f)));
    devRefs.push({ name: `curated:${f}`, set: new Set(mons.map(m => toId(m.species))) });
  }
  const champMons = assertLegalTeam(validateTeamFile('data/teams/champion-balance-v2.txt'));
  const champRef = { name: 'champion-balance-v2', set: new Set(champMons.map(m => toId(m.species))) };

  const validated: Array<{
    name: string;
    archetype: string;
    source: string;
    species: string[];
    exportText: string;
  }> = [];

  const audit: Record<string, { maxOverlap: number; worstPair: string }> = {
    vsTrainingRl27: { maxOverlap: 0, worstPair: '' },
    vsUntouchedTransfer6: { maxOverlap: 0, worstPair: '' },
    vsDevAndCurated: { maxOverlap: 0, worstPair: '' },
    vsChampionTeam: { maxOverlap: 0, worstPair: '' },
  };

  for (const spec of CONFIRMATION_TEAMS) {
    const mons = assertLegalTeam(validateTeamText(spec.exportText, 'gen9ou', spec.name));
    if (mons.length !== 6) throw new Error(`${spec.name} has ${mons.length} mons`);
    const spSet = new Set(mons.map(m => toId(m.species)));

    const checkGroup = (
      key: keyof typeof audit,
      refs: Array<{ name: string; set: Set<string> }>,
      limit: number,
    ) => {
      for (const r of refs) {
        const ov = overlap(spSet, r.set);
        if (ov > audit[key]!.maxOverlap) {
          audit[key] = { maxOverlap: ov, worstPair: `${spec.name} vs ${r.name}` };
        }
        if (ov > limit) {
          throw new Error(`Disjointness violation (${key}): ${spec.name} vs ${r.name} overlap=${ov} > ${limit}`);
        }
      }
    };

    checkGroup('vsTrainingRl27', rlRefs, 3);
    checkGroup('vsUntouchedTransfer6', transferRefs, 3);
    checkGroup('vsDevAndCurated', devRefs, 3);
    checkGroup('vsChampionTeam', [champRef], 3);

    validated.push({
      name: spec.name,
      archetype: spec.archetype,
      source: spec.source,
      species: mons.map(m => m.species),
      exportText: spec.exportText,
    });
  }

  const out = {
    version: 'confirmation-opponents-v1',
    format: 'gen9ou',
    validator: 'pokemon-showdown@0.11.11',
    note: 'Independent competitive confirmation pool (9 archetypes, strictly disjoint <=3/6 species from rl-opponents-v1, dev screen, champion-balance-v2, and untouched gen5-transfer-* final live-readiness pool).',
    count: validated.length,
    disjointnessAudit: audit,
    teams: validated,
  };
  const json = JSON.stringify(out, null, 2);
  writeFileSync('data/teams/confirmation-opponents-v1.json', json);
  const sha = createHash('sha256').update(json).digest('hex');
  console.log(JSON.stringify({ path: 'data/teams/confirmation-opponents-v1.json', sha256: sha, count: validated.length, disjointnessAudit: audit }, null, 2));
}

main();
