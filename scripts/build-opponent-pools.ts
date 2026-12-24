/**
 * Build and validate:
 *   1. `data/teams/rl-opponents-v1.json`: 27 genuinely competitive, archetype-faithful
 *      Gen 9 OU teams (3 per archetype across 9 archetypes), strictly legal under
 *      pinned `pokemon-showdown@0.11.11` and strictly disjoint (< 4/6 species overlap)
 *      from all 6 held-out `data/teams/fixtures/gen5-transfer-*.txt` promotion fixtures.
 *   2. `data/teams/viability-screen-10.json`: 10 representative competitive teams
 *      (including verified published high-ladder pastes) for the 200-battle permanent
 *      team viability screening (treated as seen development opponents).
 *
 * Usage:
 *   npx tsx scripts/build-opponent-pools.ts
 */
import { createHash } from 'node:crypto';
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs';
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

// ============================================================================
// Published High-Ladder Teams (verified raw imports from pokepast.es / Smogon)
// ============================================================================

const WHITEQUEEN_STALL: TeamSpec = {
  name: 'whitequeen-stall-soul-tax',
  archetype: 'stall',
  source: 'https://pokepast.es/934b850ceebf19e5 (Smogon RMT #3786791, peaked #1)',
  exportText: `Clodsire @ Heavy-Duty Boots
Ability: Unaware
Tera Type: Steel
EVs: 248 HP / 8 Def / 252 SpD
Careful Nature
- Poison Jab
- Earthquake
- Recover
- Stealth Rock

Toxapex @ Leftovers
Ability: Regenerator
Tera Type: Grass
EVs: 252 HP / 244 Def / 12 Spe
Impish Nature
- Infestation
- Baneful Bunker
- Poison Jab
- Recover

Corviknight @ Leftovers
Ability: Pressure
Tera Type: Dragon
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
IVs: 30 Spe
- Protect
- Brave Bird
- Roost
- Defog

Dondozo @ Leftovers
Ability: Unaware
Tera Type: Dark
EVs: 248 HP / 252 Def / 8 SpD
Impish Nature
- Curse
- Crunch
- Rest
- Sleep Talk

Clefable @ Sticky Barb
Ability: Magic Guard
Tera Type: Water
EVs: 252 HP / 244 SpD / 12 Spe
Calm Nature
IVs: 0 Atk
- Moonblast
- Thunder Wave
- Moonlight
- Trick

Gliscor @ Toxic Orb
Ability: Poison Heal
Tera Type: Dark
EVs: 244 HP / 12 Def / 252 Spe
Jolly Nature
- Protect
- Substitute
- Knock Off
- Toxic`,
};

const GARGANACL_SEMISTALL: TeamSpec = {
  name: 'garganacl-semistall-carl',
  archetype: 'stall',
  source: 'Smogon RMT #3743956 (Carl The Turtle, peaked #1 2066 Elo, May 2024)',
  exportText: `Garganacl @ Leftovers
Ability: Purifying Salt
Tera Type: Ghost
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Salt Cure
- Iron Defense
- Body Press
- Recover

Corviknight @ Heavy-Duty Boots
Ability: Pressure
Tera Type: Steel
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Defog
- U-turn
- Roost
- Iron Head

Blissey @ Heavy-Duty Boots
Ability: Natural Cure
Tera Type: Water
EVs: 4 HP / 252 Def / 252 SpD
Calm Nature
IVs: 0 Atk
- Seismic Toss
- Soft-Boiled
- Stealth Rock
- Calm Mind

Clodsire @ Heavy-Duty Boots
Ability: Unaware
Tera Type: Dark
EVs: 248 HP / 8 Def / 252 SpD
Careful Nature
- Earthquake
- Recover
- Toxic
- Spikes

Dondozo @ Heavy-Duty Boots
Ability: Unaware
Tera Type: Fighting
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Curse
- Waterfall
- Rest
- Sleep Talk

Gliscor @ Toxic Orb
Ability: Poison Heal
Tera Type: Water
EVs: 244 HP / 252 Def / 12 SpD
Impish Nature
- Earthquake
- Spikes
- Protect
- Knock Off`,
};

const ABSOLUTE_TERRITORY: TeamSpec = {
  name: 'absolute-territory-bo',
  archetype: 'bulky-offense',
  source: 'https://pokepast.es/6dafb3fd054b4f37 (Smogon high-ladder #4)',
  exportText: `Kyurem @ Assault Vest
Ability: Pressure
Tera Type: Poison
EVs: 236 Def / 176 SpA / 96 Spe
Modest Nature
IVs: 0 Atk
- Ice Beam
- Freeze-Dry
- Earth Power
- Body Press

Great Tusk @ Rocky Helmet
Ability: Protosynthesis
Tera Type: Fire
EVs: 248 HP / 4 Atk / 4 Def / 252 Spe
Jolly Nature
- Headlong Rush
- Ice Spinner
- Rapid Spin
- Stealth Rock

Hatterene @ Air Balloon
Ability: Magic Bounce
Tera Type: Water
EVs: 248 HP / 204 Def / 56 Spe
Bold Nature
- Psychic Noise
- Draining Kiss
- Pain Split
- Nuzzle

Samurott-Hisui @ Assault Vest
Ability: Sharpness
Tera Type: Poison
EVs: 216 HP / 16 Atk / 220 SpD / 56 Spe
Adamant Nature
- Ceaseless Edge
- Flip Turn
- Sucker Punch
- Knock Off

Tornadus-Therian @ Life Orb
Ability: Regenerator
Tera Type: Steel
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Nasty Plot
- Bleakwind Storm
- Heat Wave
- Grass Knot

Gholdengo @ Choice Scarf
Ability: Good as Gold
Tera Type: Steel
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Shadow Ball
- Make It Rain
- Trick
- Recover`,
};

const HUSALI_RAIN: TeamSpec = {
  name: 'husali-tatsugiri-rain',
  archetype: 'rain',
  source: 'https://pokepast.es/0735eb2a042b85e1 (Husali, reported #6, live #7 Dec 2026)',
  exportText: `Pelipper @ Damp Rock
Ability: Drizzle
Tera Type: Poison
EVs: 248 HP / 176 Def / 84 SpD
Relaxed Nature
IVs: 0 Spe
- Hurricane
- U-turn
- Roost
- Surf

Basculegion @ Choice Band
Ability: Swift Swim
Tera Type: Water
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Wave Crash
- Flip Turn
- Aqua Jet
- Psychic Fangs

Tatsugiri @ Assault Vest
Ability: Storm Drain
Tera Type: Fairy
EVs: 252 HP / 32 SpA / 140 SpD / 84 Spe
Modest Nature
- Draco Meteor
- Surf
- Rapid Spin
- Mirror Coat

Tornadus-Therian @ Life Orb
Ability: Regenerator
Tera Type: Flying
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Hurricane
- Nasty Plot
- Weather Ball
- Grass Knot

Raging Bolt @ Booster Energy
Ability: Protosynthesis
Tera Type: Fairy
EVs: 200 HP / 252 SpA / 56 Spe
Modest Nature
IVs: 20 Atk
- Thunderclap
- Dragon Pulse
- Weather Ball
- Thunder

Kingambit @ Shuca Berry
Ability: Supreme Overlord
Tera Type: Fairy
EVs: 252 Atk / 4 SpD / 252 Spe
Jolly Nature
- Swords Dance
- Low Kick
- Iron Head
- Sucker Punch`,
};

const PUBLISHED_HAZARD_STACK: TeamSpec = {
  name: 'published-ogerpon-gholdengo-hazards',
  archetype: 'hazard-stack',
  source: 'https://pokepast.es/bd50723949cff2eb (Smogon SV OU Hazard Stack)',
  exportText: `Ogerpon-Wellspring @ Wellspring Mask
Ability: Water Absorb
Tera Type: Water
EVs: 252 Atk / 4 SpD / 252 Spe
Jolly Nature
- Swords Dance
- Encore
- Ivy Cudgel
- Power Whip

Great Tusk @ Heavy-Duty Boots
Ability: Protosynthesis
Tera Type: Steel
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Rapid Spin
- Stealth Rock
- Earthquake
- Knock Off

Gliscor @ Toxic Orb
Ability: Poison Heal
Tera Type: Water
EVs: 252 HP / 190 Def / 66 SpD
Careful Nature
- Spikes
- Protect
- Toxic
- Knock Off

Gholdengo @ Covert Cloak
Ability: Good as Gold
Tera Type: Fairy
EVs: 252 HP / 196 Def / 60 Spe
Bold Nature
IVs: 0 Atk
- Hex
- Thunder Wave
- Recover
- Make It Rain

Kingambit @ Heavy-Duty Boots
Ability: Supreme Overlord
Tera Type: Dark
EVs: 200 HP / 252 Atk / 56 Spe
Adamant Nature
- Swords Dance
- Kowtow Cleave
- Sucker Punch
- Low Kick

Raging Bolt @ Choice Specs
Ability: Protosynthesis
Tera Type: Fairy
EVs: 252 SpA / 4 SpD / 252 Spe
Modest Nature
IVs: 20 Atk
- Draco Meteor
- Thunderbolt
- Thunderclap
- Volt Switch`,
};

const PUBLISHED_WEBS_HO: TeamSpec = {
  name: 'published-ribombee-webs-ho',
  archetype: 'hyper-offense',
  source: 'https://pokepast.es/50106304f59304b4 (Smogon SV OU Sticky Web HO)',
  exportText: `Ribombee @ Focus Sash
Ability: Shield Dust
Tera Type: Steel
EVs: 4 Def / 252 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Sunny Day
- Moonblast
- Sticky Web
- Psychic

Great Tusk @ Leftovers
Ability: Protosynthesis
Tera Type: Electric
EVs: 232 Atk / 24 SpD / 252 Spe
Jolly Nature
- Bulk Up
- Ice Spinner
- Earthquake
- Rapid Spin

Gholdengo @ Air Balloon
Ability: Good as Gold
Tera Type: Water
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Nasty Plot
- Make It Rain
- Shadow Ball
- Psyshock

Manaphy @ Leftovers
Ability: Hydration
Tera Type: Dragon
EVs: 248 HP / 8 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Take Heart
- Acid Armor
- Scald
- Stored Power

Kingambit @ Leftovers
Ability: Supreme Overlord
Tera Type: Flying
EVs: 252 Atk / 4 SpD / 252 Spe
Adamant Nature
- Swords Dance
- Kowtow Cleave
- Sucker Punch
- Iron Head

Iron Moth @ Booster Energy
Ability: Quark Drive
Tera Type: Ghost
EVs: 124 Def / 132 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Fiery Dance
- Sludge Wave
- Energy Ball
- Substitute`,
};

// ============================================================================
// 27-Team Archetype-Faithful RL Opponent Pool (3 per archetype, < 4/6 overlap
// with all 6 held-out gen5-transfer-*.txt promotion fixtures)
// ============================================================================

const RL_OPPONENTS_27: TeamSpec[] = [
  // --- 1. BALANCE (3) ---
  {
    name: 'rl-balance-01-glowking-lando',
    archetype: 'balance',
    source: 'Competitive Gen 9 OU Slowking-Galar + Landorus-T + Zamazenta Balance',
    exportText: `Slowking-Galar @ Heavy-Duty Boots
Ability: Regenerator
Tera Type: Water
EVs: 252 HP / 16 Def / 240 SpD
Sassy Nature
IVs: 0 Spe
- Future Sight
- Sludge Bomb
- Chilly Reception
- Thunder Wave

Landorus-Therian @ Rocky Helmet
Ability: Intimidate
Tera Type: Water
EVs: 252 HP / 240 Def / 16 Spe
Impish Nature
- Earthquake
- U-turn
- Stealth Rock
- Taunt

Zamazenta @ Leftovers
Ability: Dauntless Shield
Tera Type: Fire
EVs: 252 HP / 88 Def / 168 Spe
Jolly Nature
- Iron Defense
- Body Press
- Crunch
- Roar

Ogerpon-Wellspring @ Wellspring Mask
Ability: Water Absorb
Tera Type: Water
EVs: 252 Atk / 4 SpD / 252 Spe
Jolly Nature
- Ivy Cudgel
- Power Whip
- U-turn
- Encore

Cinderace @ Heavy-Duty Boots
Ability: Libero
Tera Type: Fire
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Pyro Ball
- U-turn
- Court Change
- Will-O-Wisp

Kingambit @ Leftovers
Ability: Supreme Overlord
Tera Type: Ghost
EVs: 212 HP / 252 Atk / 44 Spe
Adamant Nature
- Swords Dance
- Kowtow Cleave
- Sucker Punch
- Iron Head`,
  },
  {
    name: 'rl-balance-02-alomo-kyurem',
    archetype: 'balance',
    source: 'Competitive Gen 9 OU Alomomola Wish-Pass + Kyurem + Ting-Lu Balance',
    exportText: `Alomomola @ Heavy-Duty Boots
Ability: Regenerator
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Relaxed Nature
IVs: 0 Spe
- Flip Turn
- Wish
- Protect
- Scald

Ting-Lu @ Leftovers
Ability: Vessel of Ruin
Tera Type: Poison
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Earthquake
- Ruination
- Spikes
- Whirlwind

Kyurem @ Heavy-Duty Boots
Ability: Pressure
Tera Type: Ground
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Freeze-Dry
- Earth Power
- Ice Beam
- Substitute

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

Iron Treads @ Leftovers
Ability: Quark Drive
Tera Type: Ghost
EVs: 252 HP / 4 Def / 252 Spe
Jolly Nature
- Earthquake
- Knock Off
- Rapid Spin
- Stealth Rock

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
    name: 'rl-balance-03-moltres-darkrai',
    archetype: 'balance',
    source: 'Competitive Gen 9 OU Moltres + Primarina + Darkrai Balance',
    exportText: `Moltres @ Heavy-Duty Boots
Ability: Flame Body
Tera Type: Fairy
EVs: 248 HP / 248 Def / 12 Spe
Bold Nature
IVs: 0 Atk
- Flamethrower
- Roost
- U-turn
- Will-O-Wisp

Primarina @ Assault Vest
Ability: Torrent
Tera Type: Steel
EVs: 248 HP / 252 SpA / 8 SpD
Modest Nature
- Surf
- Moonblast
- Psychic Noise
- Flip Turn

Iron Treads @ Heavy-Duty Boots
Ability: Quark Drive
Tera Type: Water
EVs: 252 HP / 4 Atk / 252 Spe
Jolly Nature
- Earthquake
- Volt Switch
- Rapid Spin
- Stealth Rock

Darkrai @ Heavy-Duty Boots
Ability: Bad Dreams
Tera Type: Poison
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Dark Pulse
- Ice Beam
- Focus Blast
- Nasty Plot

Sinistcha @ Heavy-Duty Boots
Ability: Hospitality
Tera Type: Fairy
EVs: 252 HP / 160 Def / 96 Spe
Bold Nature
IVs: 0 Atk
- Matcha Gotcha
- Shadow Ball
- Calm Mind
- Strength Sap

Dragonite @ Heavy-Duty Boots
Ability: Multiscale
Tera Type: Normal
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Dragon Dance
- Extreme Speed
- Earthquake
- Roost`,
  },

  // --- 2. BULKY OFFENSE (3) ---
  ABSOLUTE_TERRITORY,
  {
    name: 'rl-bo-02-iron-crown-bolt',
    archetype: 'bulky-offense',
    source: 'Competitive Gen 9 OU Iron Crown + Landorus-T + Raging Bolt Bulky Offense',
    exportText: `Iron Crown @ Assault Vest
Ability: Quark Drive
Tera Type: Fighting
EVs: 248 HP / 252 SpA / 8 SpD
Modest Nature
- Tachyon Cutter
- Psychic Noise
- Focus Blast
- Volt Switch

Landorus-Therian @ Choice Scarf
Ability: Intimidate
Tera Type: Ground
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Earthquake
- U-turn
- Stone Edge
- Stealth Rock

Raging Bolt @ Leftovers
Ability: Protosynthesis
Tera Type: Fairy
EVs: 248 HP / 252 SpA / 8 Spe
Modest Nature
IVs: 20 Atk
- Calm Mind
- Thunderclap
- Dragon Pulse
- Thunderbolt

Ogerpon-Wellspring @ Wellspring Mask
Ability: Water Absorb
Tera Type: Water
EVs: 252 Atk / 4 SpD / 252 Spe
Jolly Nature
- Ivy Cudgel
- Horn Leech
- Play Rough
- Swords Dance

Zapdos @ Heavy-Duty Boots
Ability: Static
Tera Type: Steel
EVs: 248 HP / 244 Def / 16 Spe
Bold Nature
IVs: 0 Atk
- Discharge
- Hurricane
- Roost
- U-turn

Kingambit @ Black Glasses
Ability: Supreme Overlord
Tera Type: Dark
EVs: 200 HP / 252 Atk / 56 Spe
Adamant Nature
- Swords Dance
- Kowtow Cleave
- Sucker Punch
- Low Kick`,
  },
  {
    name: 'rl-bo-03-heatran-dragapult',
    archetype: 'bulky-offense',
    source: 'Competitive Gen 9 OU Heatran + Dragapult + Enamorus Bulky Offense',
    exportText: `Heatran @ Leftovers
Ability: Flash Fire
Tera Type: Grass
EVs: 252 HP / 232 SpD / 24 Spe
Calm Nature
IVs: 0 Atk
- Magma Storm
- Earth Power
- Taunt
- Stealth Rock

Dragapult @ Choice Specs
Ability: Infiltrator
Tera Type: Ghost
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Shadow Ball
- Draco Meteor
- Flamethrower
- U-turn

Great Tusk @ Heavy-Duty Boots
Ability: Protosynthesis
Tera Type: Steel
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Headlong Rush
- Ice Spinner
- Knock Off
- Rapid Spin

Enamorus @ Choice Scarf
Ability: Contrary
Tera Type: Fairy
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Moonblast
- Earth Power
- Mystical Fire
- Healing Wish

Primarina @ Leftovers
Ability: Torrent
Tera Type: Poison
EVs: 252 HP / 172 Def / 84 Spe
Bold Nature
IVs: 0 Atk
- Calm Mind
- Draining Kiss
- Psychic Noise
- Substitute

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

  // --- 3. HYPER OFFENSE (3) ---
  PUBLISHED_WEBS_HO,
  {
    name: 'rl-ho-02-glimmora-setup',
    archetype: 'hyper-offense',
    source: 'Competitive Gen 9 OU Glimmora Lead + Double Booster Hyper Offense',
    exportText: `Glimmora @ Focus Sash
Ability: Toxic Debris
Tera Type: Ghost
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Stealth Rock
- Mortal Spin
- Earth Power
- Power Gem

Iron Valiant @ Booster Energy
Ability: Quark Drive
Tera Type: Electric
EVs: 4 Atk / 252 SpA / 252 Spe
Naive Nature
- Moonblast
- Close Combat
- Thunderbolt
- Encore

Iron Boulder @ Booster Energy
Ability: Quark Drive
Tera Type: Fighting
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Mighty Cleave
- Zen Headbutt
- Close Combat
- Swords Dance

Ceruledge @ Focus Sash
Ability: Weak Armor
Tera Type: Ghost
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Bitter Blade
- Poltergeist
- Shadow Sneak
- Swords Dance

Raging Bolt @ Booster Energy
Ability: Protosynthesis
Tera Type: Fairy
EVs: 128 HP / 252 SpA / 128 Spe
Modest Nature
IVs: 20 Atk
- Calm Mind
- Thunderclap
- Dragon Pulse
- Thunderbolt

Darkrai @ Life Orb
Ability: Bad Dreams
Tera Type: Poison
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Nasty Plot
- Dark Pulse
- Ice Beam
- Sludge Bomb`,
  },
  {
    name: 'rl-ho-03-terrain-psyspam',
    archetype: 'hyper-offense',
    source: 'Competitive Gen 9 OU Indeedee Psychic Terrain Hyper Offense',
    exportText: `Indeedee @ Terrain Extender
Ability: Psychic Surge
Tera Type: Fairy
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Expanding Force
- Dazzling Gleam
- Encore
- Healing Wish

Iron Crown @ Booster Energy
Ability: Quark Drive
Tera Type: Water
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 20 Atk
- Calm Mind
- Expanding Force
- Tachyon Cutter
- Focus Blast

Hawlucha @ Psychic Seed
Ability: Unburden
Tera Type: Flying
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Swords Dance
- Acrobatics
- Close Combat
- Encore

Polteageist @ Focus Sash
Ability: Weak Armor
Tera Type: Fighting
EVs: 252 SpA / 4 SpD / 252 Spe
Modest Nature
IVs: 0 Atk
- Shell Smash
- Stored Power
- Shadow Ball
- Giga Drain

Iron Treads @ Booster Energy
Ability: Quark Drive
Tera Type: Ghost
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Stealth Rock
- Rapid Spin
- Earthquake
- Steel Beam

Ogerpon-Cornerstone @ Cornerstone Mask
Ability: Sturdy
Tera Type: Rock
EVs: 252 Atk / 4 SpD / 252 Spe
Jolly Nature
- Ivy Cudgel
- Power Whip
- Superpower
- Swords Dance`,
  },

  // --- 4. STALL (3) --- (kept < 4/6 overlap vs gen5-transfer-stall: Blissey, Dondozo, Gliscor, Clodsire, Alomomola, Corviknight)
  {
    name: 'rl-stall-01-clef-skarm-pex',
    archetype: 'stall',
    source: 'Competitive Gen 9 OU Unaware Clefable + Skarmory + Toxapex Stall',
    exportText: `Clefable @ Heavy-Duty Boots
Ability: Unaware
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
IVs: 0 Atk
- Moonblast
- Moonlight
- Knock Off
- Stealth Rock

Skarmory @ Heavy-Duty Boots
Ability: Sturdy
Tera Type: Dragon
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Body Press
- Roost
- Spikes
- Whirlwind

Toxapex @ Heavy-Duty Boots
Ability: Regenerator
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
IVs: 0 Atk
- Surf
- Recover
- Haze
- Toxic Spikes

Blissey @ Heavy-Duty Boots
Ability: Natural Cure
Tera Type: Dark
EVs: 4 HP / 252 Def / 252 SpD
Calm Nature
IVs: 0 Atk
- Seismic Toss
- Soft-Boiled
- Calm Mind
- Shadow Ball

Weezing-Galar @ Heavy-Duty Boots
Ability: Neutralizing Gas
Tera Type: Steel
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
IVs: 0 Atk
- Strange Steam
- Defog
- Pain Split
- Will-O-Wisp

Gliscor @ Toxic Orb
Ability: Poison Heal
Tera Type: Water
EVs: 244 HP / 12 Def / 252 SpD
Careful Nature
- Earthquake
- Protect
- Toxic
- Knock Off`,
  },
  {
    name: 'rl-stall-02-dozo-garg-mandibuzz',
    archetype: 'stall',
    source: 'Competitive Gen 9 OU Dondozo + Garganacl + Mandibuzz Semistall',
    exportText: `Dondozo @ Heavy-Duty Boots
Ability: Unaware
Tera Type: Dark
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Waterfall
- Curse
- Rest
- Sleep Talk

Garganacl @ Leftovers
Ability: Purifying Salt
Tera Type: Fairy
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Salt Cure
- Recover
- Stealth Rock
- Protect

Mandibuzz @ Heavy-Duty Boots
Ability: Overcoat
Tera Type: Steel
EVs: 248 HP / 244 Def / 16 Spe
Impish Nature
- Foul Play
- Roost
- Defog
- U-turn

Clodsire @ Heavy-Duty Boots
Ability: Unaware
Tera Type: Steel
EVs: 248 HP / 8 Def / 252 SpD
Careful Nature
- Earthquake
- Recover
- Toxic
- Spikes

Pecharunt @ Heavy-Duty Boots
Ability: Poison Puppeteer
Tera Type: Ghost
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
IVs: 0 Atk
- Malignant Chain
- Hex
- Recover
- Parting Shot

Alomomola @ Heavy-Duty Boots
Ability: Regenerator
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Wish
- Protect
- Flip Turn
- Scald`,
  },
  {
    name: 'rl-stall-03-cress-skarm-clod',
    archetype: 'stall',
    source: 'Competitive Gen 9 OU Cresselia + Skarmory + Clodsire + Toxapex Stall',
    exportText: `Cresselia @ Heavy-Duty Boots
Ability: Levitate
Tera Type: Poison
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
IVs: 0 Atk
- Calm Mind
- Stored Power
- Moonblast
- Moonlight

Skarmory @ Rocky Helmet
Ability: Sturdy
Tera Type: Ghost
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Body Press
- Roost
- Spikes
- Iron Defense

Clodsire @ Heavy-Duty Boots
Ability: Unaware
Tera Type: Dark
EVs: 248 HP / 8 Def / 252 SpD
Careful Nature
- Earthquake
- Recover
- Stealth Rock
- Toxic

Toxapex @ Leftovers
Ability: Regenerator
Tera Type: Grass
EVs: 252 HP / 244 Def / 12 Spe
Impish Nature
- Infestation
- Baneful Bunker
- Poison Jab
- Recover

Talonflame @ Heavy-Duty Boots
Ability: Flame Body
Tera Type: Steel
EVs: 248 HP / 204 Def / 56 Spe
Jolly Nature
- Brave Bird
- Roost
- Defog
- Will-O-Wisp

Blissey @ Heavy-Duty Boots
Ability: Natural Cure
Tera Type: Ghost
EVs: 4 HP / 252 Def / 252 SpD
Calm Nature
IVs: 0 Atk
- Seismic Toss
- Soft-Boiled
- Heal Bell
- Stealth Rock`,
  },

  // --- 5. HAZARD STACK (3) ---
  PUBLISHED_HAZARD_STACK,
  {
    name: 'rl-hazards-02-tinglu-gholdengo-pult',
    archetype: 'hazard-stack',
    source: 'Competitive Gen 9 OU Ting-Lu + Gholdengo + Skarmory Hazard Stack',
    exportText: `Ting-Lu @ Leftovers
Ability: Vessel of Ruin
Tera Type: Ghost
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Earthquake
- Ruination
- Stealth Rock
- Whirlwind

Skarmory @ Rocky Helmet
Ability: Sturdy
Tera Type: Dragon
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Body Press
- Roost
- Spikes
- Whirlwind

Gholdengo @ Air Balloon
Ability: Good as Gold
Tera Type: Fairy
EVs: 252 HP / 196 Def / 60 Spe
Bold Nature
IVs: 0 Atk
- Make It Rain
- Shadow Ball
- Recover
- Nasty Plot

Dragapult @ Heavy-Duty Boots
Ability: Infiltrator
Tera Type: Ghost
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Hex
- Draco Meteor
- Will-O-Wisp
- U-turn

Ogerpon-Wellspring @ Wellspring Mask
Ability: Water Absorb
Tera Type: Water
EVs: 252 Atk / 4 SpD / 252 Spe
Jolly Nature
- Ivy Cudgel
- Power Whip
- Knock Off
- U-turn

Iron Valiant @ Choice Specs
Ability: Quark Drive
Tera Type: Fairy
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Moonblast
- Aura Sphere
- Shadow Ball
- Trick`,
  },
  {
    name: 'rl-hazards-03-hamurott-tinkaton',
    archetype: 'hazard-stack',
    source: 'Competitive Gen 9 OU Samurott-Hisui + Tinkaton + Pecharunt Hazard Stack',
    exportText: `Samurott-Hisui @ Focus Sash
Ability: Sharpness
Tera Type: Ghost
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Ceaseless Edge
- Razor Shell
- Aqua Jet
- Encore

Tinkaton @ Air Balloon
Ability: Pickpocket
Tera Type: Water
EVs: 252 HP / 24 SpD / 232 Spe
Jolly Nature
- Gigaton Hammer
- Knock Off
- Stealth Rock
- Encore

Pecharunt @ Heavy-Duty Boots
Ability: Poison Puppeteer
Tera Type: Dark
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
IVs: 0 Atk
- Malignant Chain
- Hex
- Recover
- Parting Shot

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

Landorus-Therian @ Rocky Helmet
Ability: Intimidate
Tera Type: Water
EVs: 252 HP / 240 Def / 16 Spe
Impish Nature
- Earthquake
- U-turn
- Stone Edge
- Taunt

Kingambit @ Leftovers
Ability: Supreme Overlord
Tera Type: Flying
EVs: 212 HP / 252 Atk / 44 Spe
Adamant Nature
- Swords Dance
- Kowtow Cleave
- Sucker Punch
- Iron Head`,
  },

  // --- 6. RAIN (3) ---
  HUSALI_RAIN,
  {
    name: 'rl-rain-02-pelipper-barraskewda',
    archetype: 'rain',
    source: 'Competitive Gen 9 OU Pelipper + Barraskewda + Zapdos + Iron Treads Rain',
    exportText: `Pelipper @ Damp Rock
Ability: Drizzle
Tera Type: Ground
EVs: 248 HP / 252 Def / 8 SpD
Bold Nature
- Surf
- Hurricane
- U-turn
- Roost

Barraskewda @ Choice Band
Ability: Swift Swim
Tera Type: Water
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Liquidation
- Flip Turn
- Aqua Jet
- Close Combat

Zapdos @ Heavy-Duty Boots
Ability: Static
Tera Type: Water
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Thunder
- Hurricane
- Weather Ball
- Roost

Iron Treads @ Leftovers
Ability: Quark Drive
Tera Type: Water
EVs: 252 HP / 4 Atk / 252 Spe
Jolly Nature
- Stealth Rock
- Rapid Spin
- Earthquake
- Volt Switch

Ogerpon-Wellspring @ Wellspring Mask
Ability: Water Absorb
Tera Type: Water
EVs: 252 Atk / 4 SpD / 252 Spe
Jolly Nature
- Ivy Cudgel
- Power Whip
- Swords Dance
- Encore

Kingambit @ Black Glasses
Ability: Supreme Overlord
Tera Type: Dark
EVs: 200 HP / 252 Atk / 56 Spe
Adamant Nature
- Swords Dance
- Kowtow Cleave
- Sucker Punch
- Low Kick`,
  },
  {
    name: 'rl-rain-03-pelipper-kingdra-manaphy',
    archetype: 'rain',
    source: 'Competitive Gen 9 OU Pelipper + Kingdra + Manaphy + Ferro-less Rain',
    exportText: `Pelipper @ Damp Rock
Ability: Drizzle
Tera Type: Steel
EVs: 248 HP / 252 Def / 8 SpD
Relaxed Nature
IVs: 0 Spe
- Surf
- Hurricane
- U-turn
- Roost

Kingdra @ Choice Specs
Ability: Swift Swim
Tera Type: Water
EVs: 252 SpA / 4 SpD / 252 Spe
Modest Nature
IVs: 0 Atk
- Hydro Pump
- Draco Meteor
- Surf
- Hurricane

Manaphy @ Leftovers
Ability: Hydration
Tera Type: Grass
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Tail Glow
- Surf
- Ice Beam
- Rest

Tornadus-Therian @ Heavy-Duty Boots
Ability: Regenerator
Tera Type: Steel
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Hurricane
- Weather Ball
- Knock Off
- U-turn

Landorus-Therian @ Rocky Helmet
Ability: Intimidate
Tera Type: Water
EVs: 252 HP / 240 Def / 16 Spe
Impish Nature
- Stealth Rock
- Earthquake
- U-turn
- Taunt

Scizor @ Choice Band
Ability: Technician
Tera Type: Water
EVs: 248 HP / 252 Atk / 8 SpD
Adamant Nature
- Bullet Punch
- U-turn
- Close Combat
- Knock Off`,
  },

  // --- 7. SUN (3) --- (kept < 4/6 overlap vs gen5-transfer-sun: Torkoal, Walking Wake, Venusaur, Raging Bolt, Great Tusk, Hatterene)
  {
    name: 'rl-sun-01-torkoal-ceruledge-moth',
    archetype: 'sun',
    source: 'Competitive Gen 9 OU Torkoal + Walking Wake + Ceruledge + Iron Moth Sun',
    exportText: `Torkoal @ Heat Rock
Ability: Drought
Tera Type: Flying
EVs: 248 HP / 252 Def / 8 SpD
Bold Nature
- Lava Plume
- Rapid Spin
- Stealth Rock
- Will-O-Wisp

Walking Wake @ Choice Specs
Ability: Protosynthesis
Tera Type: Water
EVs: 12 HP / 244 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Hydro Steam
- Draco Meteor
- Flamethrower
- Flip Turn

Iron Moth @ Heavy-Duty Boots
Ability: Quark Drive
Tera Type: Grass
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Fiery Dance
- Sludge Wave
- Solar Beam
- Morning Sun

Ceruledge @ Heavy-Duty Boots
Ability: Flash Fire
Tera Type: Fire
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Bitter Blade
- Poltergeist
- Shadow Sneak
- Swords Dance

Cinderace @ Heavy-Duty Boots
Ability: Libero
Tera Type: Fire
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Pyro Ball
- U-turn
- Court Change
- High Jump Kick

Lilligant-Hisui @ Life Orb
Ability: Chlorophyll
Tera Type: Fire
EVs: 252 Atk / 4 SpD / 252 Spe
Adamant Nature
- Solar Blade
- Close Combat
- Victory Dance
- Ice Spinner`,
  },
  {
    name: 'rl-sun-02-ninetales-bolt-tusk',
    archetype: 'sun',
    source: 'Competitive Gen 9 OU Ninetales + Raging Bolt + Great Tusk + Venusaur Sun',
    exportText: `Ninetales @ Heat Rock
Ability: Drought
Tera Type: Grass
EVs: 248 HP / 8 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Flamethrower
- Will-O-Wisp
- Encore
- Healing Wish

Raging Bolt @ Choice Specs
Ability: Protosynthesis
Tera Type: Electric
EVs: 252 SpA / 4 SpD / 252 Spe
Modest Nature
IVs: 20 Atk
- Thunderclap
- Thunderbolt
- Draco Meteor
- Weather Ball

Great Tusk @ Heavy-Duty Boots
Ability: Protosynthesis
Tera Type: Ground
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Headlong Rush
- Ice Spinner
- Rapid Spin
- Stealth Rock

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

Kingambit @ Black Glasses
Ability: Supreme Overlord
Tera Type: Fire
EVs: 200 HP / 252 Atk / 56 Spe
Adamant Nature
- Swords Dance
- Kowtow Cleave
- Sucker Punch
- Low Kick

Moltres @ Heavy-Duty Boots
Ability: Flame Body
Tera Type: Fairy
EVs: 248 HP / 248 Def / 12 Spe
Bold Nature
IVs: 0 Atk
- Flamethrower
- Roost
- U-turn
- Scorching Sands`,
  },
  {
    name: 'rl-sun-03-torkoal-wake-slither',
    archetype: 'sun',
    source: 'Competitive Gen 9 OU Torkoal + Walking Wake + Slither Wing + Cresselia Sun',
    exportText: `Torkoal @ Heat Rock
Ability: Drought
Tera Type: Water
EVs: 248 HP / 252 Def / 8 SpD
Bold Nature
- Lava Plume
- Body Press
- Stealth Rock
- Rapid Spin

Walking Wake @ Choice Specs
Ability: Protosynthesis
Tera Type: Fire
EVs: 12 HP / 244 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Hydro Steam
- Draco Meteor
- Flamethrower
- Dragon Pulse

Slither Wing @ Choice Band
Ability: Protosynthesis
Tera Type: Bug
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- First Impression
- Close Combat
- U-turn
- Flare Blitz

Cresselia @ Heavy-Duty Boots
Ability: Levitate
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
IVs: 0 Atk
- Moonlight
- Lunar Dance
- Ice Beam
- Thunder Wave

Heatran @ Air Balloon
Ability: Flash Fire
Tera Type: Grass
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Magma Storm
- Earth Power
- Solar Beam
- Taunt

Gholdengo @ Choice Scarf
Ability: Good as Gold
Tera Type: Steel
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Make It Rain
- Shadow Ball
- Trick
- Focus Blast`,
  },

  // --- 8. SAND (3) ---
  {
    name: 'rl-sand-01-ttar-exca-zapdos',
    archetype: 'sand',
    source: 'Competitive Gen 9 OU Tyranitar + Excadrill + Zapdos Sand Balance',
    exportText: `Tyranitar @ Smooth Rock
Ability: Sand Stream
Tera Type: Flying
EVs: 252 HP / 4 Def / 252 SpD
Careful Nature
- Knock Off
- Stone Edge
- Stealth Rock
- Thunder Wave

Excadrill @ Leftovers
Ability: Sand Rush
Tera Type: Ghost
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Earthquake
- Iron Head
- Rapid Spin
- Swords Dance

Zapdos @ Heavy-Duty Boots
Ability: Static
Tera Type: Steel
EVs: 248 HP / 244 Def / 16 Spe
Bold Nature
IVs: 0 Atk
- Discharge
- Hurricane
- Roost
- U-turn

Ogerpon-Wellspring @ Wellspring Mask
Ability: Water Absorb
Tera Type: Water
EVs: 252 Atk / 4 SpD / 252 Spe
Jolly Nature
- Ivy Cudgel
- Power Whip
- U-turn
- Encore

Gholdengo @ Air Balloon
Ability: Good as Gold
Tera Type: Fairy
EVs: 252 HP / 196 Def / 60 Spe
Bold Nature
IVs: 0 Atk
- Make It Rain
- Shadow Ball
- Recover
- Nasty Plot

Clefable @ Leftovers
Ability: Magic Guard
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Bold Nature
IVs: 0 Atk
- Moonblast
- Moonlight
- Knock Off
- Calm Mind`,
  },
  {
    name: 'rl-sand-02-hippo-exca-bolt',
    archetype: 'sand',
    source: 'Competitive Gen 9 OU Hippowdon + Excadrill + Raging Bolt Sand',
    exportText: `Hippowdon @ Smooth Rock
Ability: Sand Stream
Tera Type: Water
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Earthquake
- Slack Off
- Stealth Rock
- Whirlwind

Excadrill @ Air Balloon
Ability: Sand Rush
Tera Type: Ground
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Earthquake
- Iron Head
- Rock Slide
- Swords Dance

Raging Bolt @ Leftovers
Ability: Protosynthesis
Tera Type: Fairy
EVs: 248 HP / 252 SpA / 8 Spe
Modest Nature
IVs: 20 Atk
- Calm Mind
- Thunderclap
- Dragon Pulse
- Thunderbolt

Slowking-Galar @ Heavy-Duty Boots
Ability: Regenerator
Tera Type: Water
EVs: 252 HP / 16 Def / 240 SpD
Sassy Nature
IVs: 0 Spe
- Future Sight
- Sludge Bomb
- Chilly Reception
- Flamethrower

Tornadus-Therian @ Heavy-Duty Boots
Ability: Regenerator
Tera Type: Steel
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Bleakwind Storm
- Heat Wave
- Knock Off
- U-turn

Zamazenta @ Heavy-Duty Boots
Ability: Dauntless Shield
Tera Type: Steel
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Close Combat
- Crunch
- Ice Fang
- Heavy Slam`,
  },
  {
    name: 'rl-sand-03-ttar-exca-hydrapple',
    archetype: 'sand',
    source: 'Competitive Gen 9 OU Tyranitar + Excadrill + Hydrapple Sand Offense',
    exportText: `Tyranitar @ Choice Band
Ability: Sand Stream
Tera Type: Rock
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Stone Edge
- Knock Off
- Low Kick
- Ice Punch

Excadrill @ Focus Sash
Ability: Sand Rush
Tera Type: Ghost
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Earthquake
- Iron Head
- Rapid Spin
- Stealth Rock

Hydrapple @ Heavy-Duty Boots
Ability: Regenerator
Tera Type: Fairy
EVs: 248 HP / 252 SpA / 8 SpD
Modest Nature
IVs: 0 Atk
- Fickle Beam
- Giga Drain
- Earth Power
- Nasty Plot

Corviknight @ Rocky Helmet
Ability: Pressure
Tera Type: Dragon
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Brave Bird
- U-turn
- Roost
- Defog

Dragapult @ Choice Specs
Ability: Infiltrator
Tera Type: Ghost
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Shadow Ball
- Draco Meteor
- Flamethrower
- U-turn

Primarina @ Assault Vest
Ability: Torrent
Tera Type: Steel
EVs: 248 HP / 252 SpA / 8 SpD
Modest Nature
- Surf
- Moonblast
- Psychic Noise
- Flip Turn`,
  },

  // --- 9. DUAL SCREENS (3) --- (kept < 4/6 overlap vs gen5-transfer-screens: Grimmsnarl, Dragonite, Gholdengo, Ogerpon-Wellspring, Zamazenta, Iron Moth)
  {
    name: 'rl-screens-01-atales-veil-ho',
    archetype: 'dual-screens',
    source: 'Competitive Gen 9 OU Ninetales-Alola Aurora Veil + Setup HO',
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

Dragonite @ Heavy-Duty Boots
Ability: Multiscale
Tera Type: Normal
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Dragon Dance
- Extreme Speed
- Earthquake
- Fire Punch

Kingambit @ Leftovers
Ability: Supreme Overlord
Tera Type: Flying
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Swords Dance
- Kowtow Cleave
- Sucker Punch
- Iron Head

Iron Valiant @ Booster Energy
Ability: Quark Drive
Tera Type: Ghost
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Calm Mind
- Moonblast
- Shadow Ball
- Focus Blast

Iron Treads @ Booster Energy
Ability: Quark Drive
Tera Type: Ground
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Stealth Rock
- Earthquake
- Ice Spinner
- Rapid Spin

Kyurem @ Loaded Dice
Ability: Pressure
Tera Type: Ground
EVs: 252 Atk / 4 SpD / 252 Spe
Jolly Nature
- Dragon Dance
- Icicle Spear
- Scale Shot
- Substitute`,
  },
  {
    name: 'rl-screens-02-grimm-bolt-manaphy',
    archetype: 'dual-screens',
    source: 'Competitive Gen 9 OU Grimmsnarl Dual Screens + Manaphy + Raging Bolt HO',
    exportText: `Grimmsnarl @ Light Clay
Ability: Prankster
Tera Type: Ghost
EVs: 252 HP / 252 Def / 4 SpD
Impish Nature
- Reflect
- Light Screen
- Parting Shot
- Spirit Break

Manaphy @ Leftovers
Ability: Hydration
Tera Type: Grass
EVs: 248 HP / 8 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Take Heart
- Acid Armor
- Scald
- Stored Power

Raging Bolt @ Booster Energy
Ability: Protosynthesis
Tera Type: Fairy
EVs: 128 HP / 252 SpA / 128 Spe
Modest Nature
IVs: 20 Atk
- Calm Mind
- Thunderclap
- Dragon Pulse
- Thunderbolt

Ceruledge @ Weakness Policy
Ability: Weak Armor
Tera Type: Ghost
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Swords Dance
- Bitter Blade
- Poltergeist
- Shadow Sneak

Iron Treads @ Booster Energy
Ability: Quark Drive
Tera Type: Ground
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Stealth Rock
- Rapid Spin
- Earthquake
- Ice Spinner

Kingambit @ Black Glasses
Ability: Supreme Overlord
Tera Type: Dark
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Swords Dance
- Kowtow Cleave
- Sucker Punch
- Low Kick`,
  },
  {
    name: 'rl-screens-03-deoxys-screens-ho',
    archetype: 'dual-screens',
    source: 'Competitive Gen 9 OU Deoxys-Speed Dual Screens + Darkrai + Iron Boulder HO',
    exportText: `Deoxys-Speed @ Light Clay
Ability: Pressure
Tera Type: Ghost
EVs: 248 HP / 8 Def / 252 Spe
Timid Nature
IVs: 0 Atk
- Reflect
- Light Screen
- Taunt
- Psycho Boost

Darkrai @ Leftovers
Ability: Bad Dreams
Tera Type: Poison
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
IVs: 0 Atk
- Nasty Plot
- Dark Pulse
- Ice Beam
- Focus Blast

Iron Boulder @ Booster Energy
Ability: Quark Drive
Tera Type: Fighting
EVs: 252 Atk / 4 Def / 252 Spe
Jolly Nature
- Swords Dance
- Mighty Cleave
- Zen Headbutt
- Close Combat

Sinistcha @ Leftovers
Ability: Heatproof
Tera Type: Poison
EVs: 252 HP / 160 Def / 96 Spe
Bold Nature
IVs: 0 Atk
- Calm Mind
- Iron Defense
- Matcha Gotcha
- Strength Sap

Rillaboom @ Grassy Seed
Ability: Grassy Surge
Tera Type: Fire
EVs: 252 Atk / 4 Def / 252 Spe
Adamant Nature
- Swords Dance
- Grassy Glide
- Acrobatics
- High Horsepower

Enamorus @ Heavy-Duty Boots
Ability: Contrary
Tera Type: Fairy
EVs: 252 SpA / 4 SpD / 252 Spe
Timid Nature
- Superpower
- Moonblast
- Earth Power
- Mystical Fire`,
  },
];

// 10 representative competitive teams for the 200-battle team viability screening
const VIABILITY_SCREEN_10: TeamSpec[] = [
  WHITEQUEEN_STALL, // 1. Stall (#1 WhiteQueen)
  GARGANACL_SEMISTALL, // 2. Semistall (#1 Carl The Turtle)
  ABSOLUTE_TERRITORY, // 3. Bulky Offense (#4 Absolute Territory)
  HUSALI_RAIN, // 4. Rain (#6 / live #7 Husali Tatsugiri Rain)
  PUBLISHED_HAZARD_STACK, // 5. Hazard Stack (published Ogerpon-W / Gholdengo / Bolt)
  PUBLISHED_WEBS_HO, // 6. Hyper Offense (published Ribombee Sticky Web HO)
  RL_OPPONENTS_27.find(t => t.name === 'rl-balance-01-glowking-lando')!, // 7. Balance
  RL_OPPONENTS_27.find(t => t.name === 'rl-sun-01-torkoal-ceruledge-moth')!, // 8. Sun
  RL_OPPONENTS_27.find(t => t.name === 'rl-sand-01-ttar-exca-zapdos')!, // 9. Sand
  RL_OPPONENTS_27.find(t => t.name === 'rl-screens-01-atales-veil-ho')!, // 10. Dual Screens
];

function loadFixtureSigs(prefix: string): Array<{ file: string; species: Set<string> }> {
  const dir = 'data/teams/fixtures';
  const out: Array<{ file: string; species: Set<string> }> = [];
  for (const f of readdirSync(dir).sort()) {
    if (!f.endsWith('.txt') || !f.startsWith(prefix)) continue;
    const t = assertLegalTeam(validateTeamFile(join(dir, f)));
    out.push({ file: f, species: new Set(t.map(m => toId(m.species))) });
  }
  return out;
}

function validateAndAuditPool(
  specs: TeamSpec[],
  transferSigs: Array<{ file: string; species: Set<string> }>,
  enforceDisjointTransfer: boolean,
) {
  const validated = [];
  const archetypeCounts: Record<string, number> = {};
  const overlapWarnings: Array<{ team: string; fixture: string; overlap: number }> = [];

  for (const spec of specs) {
    const res = validateTeamText(spec.exportText, 'gen9ou', spec.name);
    if (!res.legal || !res.team) {
      throw new Error(`ILLEGAL TEAM ${spec.name}: ${(res.problems ?? []).join('; ')}`);
    }
    const species = res.team.map(m => m.species);
    const sig = new Set(species.map(toId));

    // Archetype coherence checks
    const abilities = new Set(res.team.map(m => toId(m.ability)));
    const moves = new Set(res.team.flatMap(m => m.moves.map(toId)));
    if (spec.archetype === 'rain' && !abilities.has('drizzle')) {
      throw new Error(`Rain team ${spec.name} missing Drizzle setter`);
    }
    if (spec.archetype === 'sun' && !abilities.has('drought')) {
      throw new Error(`Sun team ${spec.name} missing Drought setter`);
    }
    if (spec.archetype === 'sand' && !abilities.has('sandstream')) {
      throw new Error(`Sand team ${spec.name} missing Sand Stream setter`);
    }
    if (
      spec.archetype === 'dual-screens' &&
      !(moves.has('auroraveil') || (moves.has('reflect') && moves.has('lightscreen')))
    ) {
      throw new Error(`Dual Screens team ${spec.name} missing screens/Aurora Veil`);
    }
    if (
      spec.archetype === 'hazard-stack' &&
      !(moves.has('spikes') || moves.has('ceaselessedge'))
    ) {
      throw new Error(`Hazard Stack team ${spec.name} missing Spikes/Ceaseless Edge`);
    }

    for (const fx of transferSigs) {
      let overlap = 0;
      for (const sp of sig) if (fx.species.has(sp)) overlap++;
      if (overlap >= 4) {
        if (enforceDisjointTransfer) {
          throw new Error(`DISJOINTNESS VIOLATION: ${spec.name} shares ${overlap}/6 with held-out ${fx.file}`);
        }
        overlapWarnings.push({ team: spec.name, fixture: fx.file, overlap });
      }
    }

    archetypeCounts[spec.archetype] = (archetypeCounts[spec.archetype] ?? 0) + 1;
    validated.push({
      name: spec.name,
      archetype: spec.archetype,
      source: spec.source,
      species,
      exportText: spec.exportText,
    });
  }

  return { validated, archetypeCounts, overlapWarnings };
}

function main() {
  mkdirSync('data/teams', { recursive: true });
  const transferSigs = loadFixtureSigs('gen5-transfer-');

  const rl = validateAndAuditPool(RL_OPPONENTS_27, transferSigs, true);
  const screen = validateAndAuditPool(VIABILITY_SCREEN_10, transferSigs, false);

  const rlPayload = {
    version: 'rl-opponents-v1',
    validator: 'pokemon-showdown@0.11.11',
    format: 'gen9ou',
    count: rl.validated.length,
    archetypeCounts: rl.archetypeCounts,
    disjointFromTransferFixtures: true,
    maxOverlapWithTransferFixtures: '< 4/6',
    teams: rl.validated,
  };
  const rlJson = JSON.stringify(rlPayload, null, 2);
  const rlSha = createHash('sha256').update(rlJson).digest('hex');
  writeFileSync('data/teams/rl-opponents-v1.json', rlJson);

  const screenPayload = {
    version: 'viability-screen-10-v1',
    validator: 'pokemon-showdown@0.11.11',
    format: 'gen9ou',
    note: 'Seen development / team-viability stress-test opponents (NOT untouched confirmation pool).',
    count: screen.validated.length,
    archetypeCounts: screen.archetypeCounts,
    transferFixtureOverlaps: screen.overlapWarnings,
    teams: screen.validated,
  };
  const screenJson = JSON.stringify(screenPayload, null, 2);
  const screenSha = createHash('sha256').update(screenJson).digest('hex');
  writeFileSync('data/teams/viability-screen-10.json', screenJson);

  console.log(
    JSON.stringify(
      {
        rlOpponents: { path: 'data/teams/rl-opponents-v1.json', count: rl.validated.length, archetypeCounts: rl.archetypeCounts, sha256: rlSha },
        viabilityScreen: { path: 'data/teams/viability-screen-10.json', count: screen.validated.length, archetypeCounts: screen.archetypeCounts, transferFixtureOverlaps: screen.overlapWarnings, sha256: screenSha },
      },
      null,
      2,
    ),
  );
}

main();
