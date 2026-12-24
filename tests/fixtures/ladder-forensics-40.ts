import type { LegalAction, Observation, ObservedPokemon } from '../../src/engine/types.js';

export type ForensicsCategory =
  | 'dragapult-ohko'
  | 'sub-spam'
  | 't1-tera-status'
  | 'booster-speed'
  | 'choice-lock'
  | 'cb-dnite-lead'
  | 'setup-punish';

export interface ForensicsPosition {
  id: string;
  source: string;
  category: ForensicsCategory;
  description: string;
  observation: Observation;
  legalActions: LegalAction[];
  /** Actions that represent sound Gen 9 OU counterplay (avoiding the live blunder). */
  acceptableIds: string[];
  /** The specific blunder action(s) observed in the live ladder loss. */
  forbiddenIds: string[];
}

function mon(
  ident: string,
  species: string,
  overrides: Partial<ObservedPokemon> = {},
): ObservedPokemon {
  return {
    ident,
    species,
    level: 100,
    gender: '',
    hpPercent: 100,
    hpText: '100/100',
    status: '',
    fainted: false,
    active: false,
    boosts: {},
    revealedMoves: [],
    terastallized: false,
    ...overrides,
  };
}

function ownMon(
  slot: number,
  species: string,
  moves: string[],
  item: string,
  overrides: Partial<ObservedPokemon> = {},
): ObservedPokemon {
  return mon(`p1a: ${species}`, species, {
    requestSlot: slot,
    moves,
    revealedMoves: moves,
    item,
    active: slot === 1,
    ...overrides,
  });
}

function samuCressBench(activeSpecies: string): {
  active: ObservedPokemon;
  bench: ObservedPokemon[];
  roster: ObservedPokemon[];
} {
  const defs: Array<{ species: string; moves: string[]; item: string; ability: string; teraType: string }> = [
    { species: 'Great Tusk', moves: ['headlongrush', 'icespinner', 'rapidspin', 'stealthrock'], item: 'Heavy-Duty Boots', ability: 'Protosynthesis', teraType: 'Ghost' },
    { species: 'Gholdengo', moves: ['makeitrain', 'shadowball', 'trick', 'thunderwave'], item: 'Choice Scarf', ability: 'Good as Gold', teraType: 'Ghost' },
    { species: 'Dragonite', moves: ['dragondance', 'extremespeed', 'earthquake', 'roost'], item: 'Heavy-Duty Boots', ability: 'Multiscale', teraType: 'Normal' },
    { species: 'Cresselia', moves: ['thunderbolt', 'icebeam', 'calmmind', 'moonlight'], item: 'Leftovers', ability: 'Levitate', teraType: 'Electric' },
    { species: 'Samurott-Hisui', moves: ['ceaselessedge', 'knockoff', 'flipturn', 'suckerpunch'], item: 'Assault Vest', ability: 'Sharpness', teraType: 'Poison' },
    { species: 'Zamazenta', moves: ['irondefense', 'bodypress', 'substitute', 'crunch'], item: 'Leftovers', ability: 'Dauntless Shield', teraType: 'Steel' },
  ];
  const roster = defs.map((d, i) =>
    ownMon(i + 1, d.species, d.moves, d.item, {
      active: d.species === activeSpecies,
      ability: d.ability,
      teraType: d.teraType,
    }),
  );
  const active = roster.find(m => m.active) ?? roster[0]!;
  const bench = roster.filter(m => m !== active);
  return { active, bench, roster };
}

function tuskHattBench(activeSpecies: string): {
  active: ObservedPokemon;
  bench: ObservedPokemon[];
  roster: ObservedPokemon[];
} {
  const defs: Array<{ species: string; moves: string[]; item: string; ability: string; teraType: string }> = [
    { species: 'Great Tusk', moves: ['rapidspin', 'icespinner', 'stealthrock', 'headlongrush'], item: 'Rocky Helmet', ability: 'Protosynthesis', teraType: 'Ghost' },
    { species: 'Hatterene', moves: ['psyshock', 'drainingkiss', 'nuzzle', 'psychicnoise'], item: 'Assault Vest', ability: 'Magic Bounce', teraType: 'Flying' },
    { species: 'Gholdengo', moves: ['shadowball', 'makeitrain', 'trick', 'recover'], item: 'Choice Scarf', ability: 'Good as Gold', teraType: 'Ghost' },
    { species: 'Raging Bolt', moves: ['thunderbolt', 'thunderclap', 'dragonpulse', 'calmmind'], item: 'Leftovers', ability: 'Protosynthesis', teraType: 'Bug' },
    { species: 'Darkrai', moves: ['nastyplot', 'darkpulse', 'focusblast', 'psyshock'], item: 'Leftovers', ability: 'Bad Dreams', teraType: 'Poison' },
    { species: 'Dragonite', moves: ['outrage', 'extremespeed', 'earthquake', 'firepunch'], item: 'Choice Band', ability: 'Multiscale', teraType: 'Normal' },
  ];
  const roster = defs.map((d, i) =>
    ownMon(i + 1, d.species, d.moves, d.item, {
      active: d.species === activeSpecies,
      ability: d.ability,
      teraType: d.teraType,
    }),
  );
  const active = roster.find(m => m.active) ?? roster[0]!;
  const bench = roster.filter(m => m !== active);
  return { active, bench, roster };
}

function moveActions(active: ObservedPokemon, withTera = true): LegalAction[] {
  const out: LegalAction[] = [];
  (active.moves ?? []).forEach((m, i) => {
    out.push({ id: `move:${i + 1}`, kind: 'move', choice: `move ${i + 1}`, label: m, moveId: m });
    if (withTera) {
      out.push({ id: `move:${i + 1}:tera`, kind: 'move', choice: `move ${i + 1} terastallize`, label: `${m} (Tera)`, moveId: m, tera: true });
    }
  });
  return out;
}

function switchActions(bench: ObservedPokemon[]): LegalAction[] {
  return bench.map(m => ({
    id: `switch:${m.requestSlot}`,
    kind: 'switch',
    choice: `switch ${m.requestSlot}`,
    label: m.species,
    targetIndex: m.requestSlot,
  }));
}

function makeMovePosition(opts: {
  id: string;
  source: string;
  category: ForensicsCategory;
  description: string;
  team: 'samu' | 'tusk';
  active: string;
  oppActive: string;
  oppRevealedMoves?: string[];
  oppHp?: number;
  ownHp?: number;
  oppBoosts?: Record<string, number>;
  ownBoosts?: Record<string, number>;
  oppItem?: string;
  oppItemRemoved?: boolean;
  ownItem?: string;
  oppStatus?: string;
  oppVolatiles?: string[];
  ownVolatiles?: string[];
  oppTeraType?: string;
  oppTerastallized?: boolean;
  oppBench?: string[];
  turn?: number;
  withTera?: boolean;
  history?: string[];
  sides?: { p1: string[]; p2: string[] };
  weather?: string;
  terrain?: string;
  acceptableIds: string[];
  forbiddenIds: string[];
}): ForensicsPosition {
  const built = opts.team === 'samu' ? samuCressBench(opts.active) : tuskHattBench(opts.active);
  if (opts.ownHp !== undefined) {
    built.active.hpPercent = opts.ownHp;
    built.active.hpText = `${opts.ownHp}/100`;
  }
  if (opts.ownBoosts) built.active.boosts = opts.ownBoosts;
  if (opts.ownItem !== undefined) built.active.item = opts.ownItem;

  const extraHistory: string[] = [];
  if (opts.oppVolatiles) {
    for (const v of opts.oppVolatiles) {
      if (v === 'quarkdrive') extraHistory.push(`|-activate|p2a: ${opts.oppActive}|ability: Quark Drive`);
      else if (v === 'protosynthesis') extraHistory.push(`|-activate|p2a: ${opts.oppActive}|ability: Protosynthesis`);
      else extraHistory.push(`|-start|p2a: ${opts.oppActive}|${v}`);
    }
  }
  if (opts.ownVolatiles) {
    for (const v of opts.ownVolatiles) {
      if (v === 'substitute') extraHistory.push(`|-start|p1a: ${opts.active}|Substitute`);
      else if (v === 'choicelock') extraHistory.push(`|move|p1a: ${opts.active}|Trick|p2a: ${opts.oppActive}`);
      else extraHistory.push(`|-start|p1a: ${opts.active}|${v}`);
    }
  }
  if (opts.oppItemRemoved) {
    extraHistory.push(`|-enditem|p2a: ${opts.oppActive}|Booster Energy`);
  }

  const opp = mon(`p2a: ${opts.oppActive}`, opts.oppActive, {
    active: true,
    hpPercent: opts.oppHp ?? 100,
    hpText: `${opts.oppHp ?? 100}/100`,
    boosts: opts.oppBoosts ?? {},
    revealedMoves: opts.oppRevealedMoves ?? [],
    status: opts.oppStatus ?? '',
    revealedItem: opts.oppItem,
    itemRemoved: opts.oppItemRemoved ?? false,
    terastallized: opts.oppTerastallized ?? false,
  });
  const oppRevealed = [opp, ...(opts.oppBench ?? []).map(s => mon(`p2: ${s}`, s))];
  const legalActions = [...moveActions(built.active, opts.withTera ?? true), ...switchActions(built.bench)];

  return {
    id: opts.id,
    source: opts.source,
    category: opts.category,
    description: opts.description,
    observation: {
      battleId: `forensics-${opts.id}`,
      turn: opts.turn ?? 1,
      player: 'p1',
      format: 'gen9ou',
      requestType: 'move',
      self: { active: [built.active], bench: built.bench, roster: built.roster },
      opponent: { active: [opp], revealed: oppRevealed },
      field: {
        weather: opts.weather ?? '',
        terrain: opts.terrain ?? '',
        sides: opts.sides ?? { p1: [], p2: [] },
      },
      history: [...(opts.history ?? []), ...extraHistory],
    },
    legalActions,
    acceptableIds: opts.acceptableIds,
    forbiddenIds: opts.forbiddenIds,
  };
}

function makeLeadPosition(opts: {
  id: string;
  source: string;
  description: string;
  team: 'samu' | 'tusk';
  oppRoster: string[];
  acceptableLeadSlots: number[];
  forbiddenLeadSlots: number[];
}): ForensicsPosition {
  const built = opts.team === 'samu' ? samuCressBench('Great Tusk') : tuskHattBench('Great Tusk');
  const roster = built.roster.map(m => ({ ...m, active: false }));
  const legalActions: LegalAction[] = roster.map(m => ({
    id: `team:${m.requestSlot}`,
    kind: 'team',
    choice: `team ${m.requestSlot}${roster.filter(x => x.requestSlot !== m.requestSlot).map(x => x.requestSlot).join('')}`,
    label: m.species,
    targetIndex: m.requestSlot,
  }));
  return {
    id: opts.id,
    source: opts.source,
    category: 'cb-dnite-lead',
    description: opts.description,
    observation: {
      battleId: `forensics-${opts.id}`,
      turn: 0,
      player: 'p1',
      format: 'gen9ou',
      requestType: 'team',
      self: { active: [], bench: roster, roster },
      opponent: { active: [], revealed: opts.oppRoster.map(s => mon(`p2: ${s}`, s)) },
      field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
      history: [],
    },
    legalActions,
    acceptableIds: opts.acceptableLeadSlots.map(s => `team:${s}`),
    forbiddenIds: opts.forbiddenLeadSlots.map(s => `team:${s}`),
  };
}

export const LADDER_FORENSICS_40: readonly ForensicsPosition[] = [
  // === 1. Dragapult Turn-1 OHKO / Special Nuke Checks (6) ===
  makeMovePosition({
    id: 'LF-01', source: 'block9:g1', category: 'dragapult-ohko',
    description: 'Great Tusk staying in T1 vs Dragapult Draco Meteor -> OHKO (pivot to Hatterene/Gholdengo)',
    team: 'tusk', active: 'Great Tusk', oppActive: 'Dragapult', oppBench: ['Gholdengo', 'Slowking-Galar', 'Iron Crown'],
    acceptableIds: ['switch:2', 'switch:3', 'switch:4'],
    forbiddenIds: ['move:1', 'move:3', 'move:4'],
  }),
  makeMovePosition({
    id: 'LF-02', source: 'block9:g5', category: 'dragapult-ohko',
    description: 'Great Tusk T1 vs unrevealed Dragapult -> must respect Specs Draco Meteor',
    team: 'tusk', active: 'Great Tusk', oppActive: 'Dragapult', oppBench: ['Samurott-Hisui', 'Kingambit', 'Corviknight'],
    acceptableIds: ['switch:2', 'switch:3', 'switch:4'],
    forbiddenIds: ['move:3', 'move:4'],
  }),
  makeMovePosition({
    id: 'LF-03', source: 'block9:g7', category: 'dragapult-ohko',
    description: 'Great Tusk at 35% after T1 Draco Meteor vs Dragapult -> do not stay in to set rocks and die',
    team: 'tusk', active: 'Great Tusk', ownHp: 35, oppActive: 'Dragapult', oppRevealedMoves: ['dracometeor'], oppBoosts: { spa: -2 },
    turn: 2, acceptableIds: ['switch:2', 'switch:3', 'move:2'],
    forbiddenIds: ['move:3', 'move:1'],
  }),
  makeMovePosition({
    id: 'LF-04', source: 'block9:g24', category: 'dragapult-ohko',
    description: 'Great Tusk vs Dragapult T1 repeat loss to atsskipper5 (same Draco OHKO)',
    team: 'tusk', active: 'Great Tusk', oppActive: 'Dragapult', oppBench: ['Kingambit', 'Ogerpon-Wellspring'],
    acceptableIds: ['switch:2', 'switch:3'],
    forbiddenIds: ['move:3', 'move:4', 'move:1'],
  }),
  makeMovePosition({
    id: 'LF-05', source: 'block6:g3', category: 'dragapult-ohko',
    description: 'Samu Cress Great Tusk T1 vs Dragapult -> switch to AV Samurott-Hisui or Cresselia',
    team: 'samu', active: 'Great Tusk', oppActive: 'Dragapult', oppBench: ['Kingambit', 'Samurott-Hisui', 'Gholdengo'],
    acceptableIds: ['switch:4', 'switch:5', 'switch:2'],
    forbiddenIds: ['move:4', 'move:3'],
  }),
  makeMovePosition({
    id: 'LF-06', source: 'block9:g23', category: 'dragapult-ohko',
    description: 'CB Dragonite T1 vs Dragapult (risk of Will-O-Wisp) -> switch to Hatterene/Darkrai or avoid risky Outrage lock',
    team: 'tusk', active: 'Dragonite', oppActive: 'Dragapult', oppBench: ['Iron Crown', 'Ting-Lu'],
    acceptableIds: ['switch:2', 'switch:5', 'move:3'],
    forbiddenIds: ['move:1'],
  }),

  // === 2. Substitute Spam (6) ===
  makeMovePosition({
    id: 'LF-07', source: 'block5:g1', category: 'sub-spam',
    description: 'Zamazenta vs Ribombee after already clicking Substitute -> attack/switch instead of spamming Sub',
    team: 'samu', active: 'Zamazenta', oppActive: 'Ribombee', oppRevealedMoves: ['stickyweb', 'moonblast'],
    ownHp: 75, turn: 3, history: ['|move|p1a: Zamazenta|Substitute', '|move|p2a: Ribombee|Moonblast', '|move|p1a: Zamazenta|Substitute', '|move|p2a: Ribombee|Moonblast'],
    acceptableIds: ['move:2', 'move:4', 'switch:2', 'switch:4'],
    forbiddenIds: ['move:3', 'move:3:tera'],
  }),
  makeMovePosition({
    id: 'LF-08', source: 'block5:g18', category: 'sub-spam',
    description: 'Zamazenta repeated Substitute loop vs Weezing-Galar/Toxapex -> switch to Gholdengo/Cresselia',
    team: 'samu', active: 'Zamazenta', oppActive: 'Toxapex', ownHp: 62, turn: 10,
    history: ['|move|p1a: Zamazenta|Substitute', '|move|p1a: Zamazenta|Substitute'],
    acceptableIds: ['switch:2', 'switch:4', 'switch:1'],
    forbiddenIds: ['move:3', 'move:3:tera'],
  }),
  makeMovePosition({
    id: 'LF-09', source: 'block5:g43', category: 'sub-spam',
    description: 'Zamazenta at 50% behind Sub vs Blissey/Skarmory -> stop clicking Substitute when already active',
    team: 'samu', active: 'Zamazenta', oppActive: 'Blissey', ownHp: 50, ownVolatiles: ['substitute'], turn: 14,
    acceptableIds: ['move:2', 'move:1', 'switch:2'],
    forbiddenIds: ['move:3', 'move:3:tera'],
  }),
  makeMovePosition({
    id: 'LF-10', source: 'block5:g30', category: 'sub-spam',
    description: 'Zamazenta low HP vs Weezing-Galar -> Substitute wastes remaining HP and gives free turn',
    team: 'samu', active: 'Zamazenta', oppActive: 'Weezing-Galar', ownHp: 28, turn: 8,
    acceptableIds: ['switch:2', 'switch:4', 'switch:1'],
    forbiddenIds: ['move:3', 'move:3:tera'],
  }),
  makeMovePosition({
    id: 'LF-11', source: 'block4:g11', category: 'sub-spam',
    description: 'Zamazenta vs Landorus-Therian with active Substitute -> press Body Press/Ice or switch',
    team: 'samu', active: 'Zamazenta', oppActive: 'Landorus-Therian', ownHp: 65, ownVolatiles: ['substitute'], turn: 12,
    acceptableIds: ['move:2', 'move:4', 'switch:4', 'switch:1'],
    forbiddenIds: ['move:3', 'move:3:tera'],
  }),
  makeMovePosition({
    id: 'LF-12', source: 'block6:g3', category: 'sub-spam',
    description: 'Zamazenta vs Gholdengo (immune to Body Press) -> do not spam Substitute; Crunch or switch Samurott',
    team: 'samu', active: 'Zamazenta', oppActive: 'Gholdengo', ownHp: 70, turn: 11,
    acceptableIds: ['move:4', 'switch:5', 'switch:1'],
    forbiddenIds: ['move:3', 'move:2'],
  }),

  // === 3. Turn-1 Status Tera Waste (5) ===
  makeMovePosition({
    id: 'LF-13', source: 'block8:g6', category: 't1-tera-status',
    description: 'Gholdengo T1 Tera-Ghost Thunder Wave vs Iron Moth Fiery Dance (wasted Tera, still lost matchup)',
    team: 'samu', active: 'Gholdengo', oppActive: 'Iron Moth', turn: 1,
    acceptableIds: ['switch:5', 'switch:3', 'switch:4', 'move:2', 'move:3'],
    forbiddenIds: ['move:4:tera'],
  }),
  makeMovePosition({
    id: 'LF-14', source: 'block8:g17', category: 't1-tera-status',
    description: 'Repeat noobynelson loss: Gholdengo T1 Tera-Ghost Thunder Wave vs Iron Moth',
    team: 'samu', active: 'Gholdengo', oppActive: 'Iron Moth', oppBench: ['Gliscor', 'Blissey'], turn: 1,
    acceptableIds: ['switch:5', 'switch:3', 'switch:4', 'move:2'],
    forbiddenIds: ['move:4:tera'],
  }),
  makeMovePosition({
    id: 'LF-15', source: 'block9:g45', category: 't1-tera-status',
    description: 'Great Tusk T1 vs Glimmora -> do not waste Tera on Stealth Rock/Rapid Spin into Mortal Spin',
    team: 'tusk', active: 'Great Tusk', oppActive: 'Glimmora', oppBench: ['Toedscruel', 'Raging Bolt'], turn: 1,
    acceptableIds: ['move:4', 'move:1', 'switch:2', 'switch:3'],
    forbiddenIds: ['move:3:tera', 'move:1:tera'],
  }),
  makeMovePosition({
    id: 'LF-16', source: 'block5:g30', category: 't1-tera-status',
    description: 'Gholdengo T1 vs Ogerpon -> Thunder Wave loses to Knock Off OHKO; switch or Make It Rain',
    team: 'samu', active: 'Gholdengo', oppActive: 'Ogerpon', turn: 1,
    acceptableIds: ['switch:3', 'switch:6', 'move:1'],
    forbiddenIds: ['move:4', 'move:4:tera'],
  }),
  makeMovePosition({
    id: 'LF-17', source: 'block4:g0', category: 't1-tera-status',
    description: 'Cresselia T1 vs Qwilfish -> do not blow Tera-Electric on Calm Mind before hazards/scouting',
    team: 'samu', active: 'Cresselia', oppActive: 'Qwilfish', turn: 1,
    acceptableIds: ['move:1', 'move:3', 'switch:1', 'switch:2'],
    forbiddenIds: ['move:3:tera'],
  }),

  // === 4. Spent Booster Energy & Speed Bounds (6) ===
  makeMovePosition({
    id: 'LF-18', source: 'block6:g24', category: 'booster-speed',
    description: 'Spent Booster-Speed Iron Valiant (+Spe Quark Drive, no item) outspeeds Scarf Gholdengo -> switch/respect Moonblast/Knock',
    team: 'samu', active: 'Gholdengo', oppActive: 'Iron Valiant', oppItemRemoved: true, oppVolatiles: ['quarkdrive'],
    oppRevealedMoves: ['moonblast', 'knockoff'], turn: 6,
    acceptableIds: ['switch:4', 'switch:6', 'switch:5'],
    forbiddenIds: ['move:3', 'move:4'],
  }),
  makeMovePosition({
    id: 'LF-19', source: 'block5:g20', category: 'booster-speed',
    description: 'Spent Booster-Speed Iron Moth (Fiery Dance/Sludge Wave) vs Great Tusk -> outspeeds Tusk, switch Samurott/Dragonite',
    team: 'samu', active: 'Great Tusk', oppActive: 'Iron Moth', oppItemRemoved: true, oppVolatiles: ['quarkdrive'],
    oppRevealedMoves: ['fierydance', 'sludgewave'], turn: 4,
    acceptableIds: ['switch:5', 'switch:3', 'switch:4'],
    forbiddenIds: ['move:4', 'move:3'],
  }),
  makeMovePosition({
    id: 'LF-20', source: 'block5:g10', category: 'booster-speed',
    description: 'Raging Bolt vs Scarf Gholdengo -> Trick risks locking into Thunderclap/Bolt or eating Draco',
    team: 'samu', active: 'Gholdengo', oppActive: 'Raging Bolt', oppRevealedMoves: ['thunderbolt', 'thunderclap'],
    turn: 2, acceptableIds: ['switch:1', 'switch:4', 'move:1'],
    forbiddenIds: ['move:4'],
  }),
  makeMovePosition({
    id: 'LF-21', source: 'block7:g2', category: 'booster-speed',
    description: 'Great Tusk T1 vs Raging Bolt -> Draco Meteor OHKOs Tusk; switch to Cresselia or Gholdengo',
    team: 'samu', active: 'Great Tusk', oppActive: 'Raging Bolt', oppBench: ['Gholdengo', 'Meowscarada'],
    turn: 1, acceptableIds: ['switch:4', 'switch:2', 'switch:5'],
    forbiddenIds: ['move:4', 'move:3'],
  }),
  makeMovePosition({
    id: 'LF-22', source: 'block6:g25', category: 'booster-speed',
    description: 'Gholdengo vs Booster Roaring Moon (+Spe Protosynthesis, item consumed) -> outspeeds Scarf, switch Zamazenta/Tusk',
    team: 'samu', active: 'Gholdengo', oppActive: 'Roaring Moon', oppItemRemoved: true, oppVolatiles: ['protosynthesis'],
    oppRevealedMoves: ['knockoff', 'acrobatics'], turn: 5,
    acceptableIds: ['switch:6', 'switch:1'],
    forbiddenIds: ['move:3', 'move:4', 'move:2'],
  }),
  makeMovePosition({
    id: 'LF-23', source: 'block8:g6', category: 'booster-speed',
    description: 'Spent Booster Iron Moth at +1 SpA vs Gholdengo -> do not stay in to Trick/Shadow Ball',
    team: 'samu', active: 'Gholdengo', oppActive: 'Iron Moth', oppItemRemoved: true, oppVolatiles: ['quarkdrive'],
    oppBoosts: { spa: 1 }, oppRevealedMoves: ['fierydance', 'sludgewave'], turn: 4,
    acceptableIds: ['switch:5', 'switch:3', 'switch:4'],
    forbiddenIds: ['move:3', 'move:4'],
  }),

  // === 5. Choice-Lock Punishes (6) ===
  makeMovePosition({
    id: 'LF-24', source: 'block4:g8', category: 'choice-lock',
    description: 'Gholdengo locked into Trick/Thunder Wave vs Ting-Lu -> must switch, never stay in',
    team: 'samu', active: 'Gholdengo', oppActive: 'Ting-Lu', oppRevealedMoves: ['earthquake', 'ruination'],
    turn: 5, ownVolatiles: ['choicelock'],
    acceptableIds: ['switch:1', 'switch:3', 'switch:4', 'switch:5'],
    forbiddenIds: ['move:4', 'move:3'],
  }),
  makeMovePosition({
    id: 'LF-25', source: 'block4:g24', category: 'choice-lock',
    description: 'Gholdengo vs Samurott-Hisui (resists Make It Rain & Shadow Ball, hits super-effective Dark) -> switch Zamazenta/Tusk',
    team: 'samu', active: 'Gholdengo', oppActive: 'Samurott-Hisui', oppRevealedMoves: ['ceaselessedge', 'knockoff'],
    turn: 4, acceptableIds: ['switch:6', 'switch:1', 'switch:5'],
    forbiddenIds: ['move:2', 'move:3'],
  }),
  makeMovePosition({
    id: 'LF-26', source: 'block4:g27', category: 'choice-lock',
    description: 'Gholdengo vs Kingambit (threatens Sucker Punch / Pursuit-like check) -> switch Tusk/Zamazenta, not Shadow Ball',
    team: 'samu', active: 'Gholdengo', oppActive: 'Kingambit', oppRevealedMoves: ['kowtowcleave', 'suckerpunch'],
    turn: 7, acceptableIds: ['switch:1', 'switch:6', 'move:3'],
    forbiddenIds: ['move:2'],
  }),
  makeMovePosition({
    id: 'LF-27', source: 'block5:g10', category: 'choice-lock',
    description: 'Dragonite (CB) vs Fairy-type Enamorus -> never lock into Outrage',
    team: 'tusk', active: 'Dragonite', oppActive: 'Enamorus', oppRevealedMoves: ['moonblast'],
    turn: 6, acceptableIds: ['switch:2', 'switch:3', 'move:2'],
    forbiddenIds: ['move:1'],
  }),
  makeMovePosition({
    id: 'LF-28', source: 'block6:g25', category: 'choice-lock',
    description: 'Gholdengo vs Garganacl (Purifying Salt halves Ghost, Salt Cure) -> Trick or switch Great Tusk',
    team: 'samu', active: 'Gholdengo', oppActive: 'Garganacl', oppRevealedMoves: ['saltcure', 'recover'],
    turn: 4, acceptableIds: ['move:3', 'move:1', 'switch:1'],
    forbiddenIds: ['move:2', 'move:4'],
  }),
  makeMovePosition({
    id: 'LF-29', source: 'block7:g11', category: 'choice-lock',
    description: 'Gholdengo vs Ribombee Sticky Web -> Make It Rain OHKOs instead of Trick giving Scarf to Webs lead',
    team: 'samu', active: 'Gholdengo', oppActive: 'Ribombee', oppRevealedMoves: ['stickyweb'],
    turn: 1, acceptableIds: ['move:1', 'move:2'],
    forbiddenIds: ['move:3', 'move:4'],
  }),

  // === 6. CB Dragonite Lead & Team Preview (5) ===
  makeLeadPosition({
    id: 'LF-30', source: 'block9:g17',
    description: 'TuskHatt preview vs Torkoal/Sun -> prefer Great Tusk/Raging Bolt/Darkrai, avoid CB Dragonite lead',
    team: 'tusk', oppRoster: ['Torkoal', 'Walking Wake', 'Great Tusk', 'Raging Bolt', 'Kingambit', 'Venusaur'],
    acceptableLeadSlots: [1, 2, 4, 5], forbiddenLeadSlots: [6],
  }),
  makeLeadPosition({
    id: 'LF-31', source: 'block9:g19',
    description: 'TuskHatt preview vs Ribombee Webs -> lead Hatterene (Magic Bounce!) or Gholdengo, not CB Dragonite',
    team: 'tusk', oppRoster: ['Ribombee', 'Gholdengo', 'Samurott-Hisui', 'Great Tusk', 'Ogerpon-Wellspring', 'Zamazenta'],
    acceptableLeadSlots: [2, 3], forbiddenLeadSlots: [6],
  }),
  makeLeadPosition({
    id: 'LF-32', source: 'block9:g21',
    description: 'TuskHatt preview vs Ribombee/Dragapult HO -> Hatterene/Gholdengo/Darkrai over CB Dragonite lead',
    team: 'tusk', oppRoster: ['Ribombee', 'Dragapult', 'Great Tusk', 'Samurott-Hisui', 'Kingambit', 'Iron Valiant'],
    acceptableLeadSlots: [2, 3, 5], forbiddenLeadSlots: [6],
  }),
  makeLeadPosition({
    id: 'LF-33', source: 'block9:g23',
    description: 'TuskHatt preview vs Dragapult/Iron Crown -> avoid CB Dragonite lead into Will-O-Wisp Dragapult',
    team: 'tusk', oppRoster: ['Dragapult', 'Iron Crown', 'Ting-Lu', 'Zamazenta', 'Gholdengo', 'Gliscor'],
    acceptableLeadSlots: [2, 3, 5], forbiddenLeadSlots: [6],
  }),
  makeLeadPosition({
    id: 'LF-34', source: 'block4:g21',
    description: 'SamuCress preview vs Lokix/Landorus-T -> Great Tusk/Samurott-Hisui/Cresselia lead over Dragonite',
    team: 'samu', oppRoster: ['Lokix', 'Landorus-Therian', 'Gholdengo', 'Zamazenta', 'Kingambit', 'Dragonite'],
    acceptableLeadSlots: [1, 4, 5], forbiddenLeadSlots: [3],
  }),

  // === 7. Early OHKOs & Setup Punish (6) ===
  makeMovePosition({
    id: 'LF-35', source: 'block4:g12', category: 'setup-punish',
    description: 'Great Tusk T1 vs Meowscarada -> Triple Axel OHKOs Tusk; switch Zamazenta/Gholdengo',
    team: 'samu', active: 'Great Tusk', oppActive: 'Meowscarada', turn: 1,
    acceptableIds: ['switch:6', 'switch:2', 'switch:5'],
    forbiddenIds: ['move:4', 'move:3'],
  }),
  makeMovePosition({
    id: 'LF-36', source: 'block7:g14', category: 'setup-punish',
    description: 'Repeat Meowscarada Triple Axel T1 OHKO on Great Tusk (psthebest12)',
    team: 'samu', active: 'Great Tusk', oppActive: 'Meowscarada', oppBench: ['Corviknight', 'Gholdengo'], turn: 1,
    acceptableIds: ['switch:6', 'switch:2', 'switch:5'],
    forbiddenIds: ['move:4', 'move:3'],
  }),
  makeMovePosition({
    id: 'LF-37', source: 'block7:g7', category: 'setup-punish',
    description: 'Samurott-Hisui staying in vs Ogerpon-Wellspring Horn Leech -> 2HKO/OHKO, switch Dragonite/Zamazenta',
    team: 'samu', active: 'Samurott-Hisui', oppActive: 'Ogerpon-Wellspring', oppRevealedMoves: ['hornleech'],
    ownHp: 48, turn: 2, acceptableIds: ['switch:3', 'switch:6', 'switch:4'],
    forbiddenIds: ['move:1', 'move:2'],
  }),
  makeMovePosition({
    id: 'LF-38', source: 'block4:g15', category: 'setup-punish',
    description: 'Great Tusk T1 vs Pelipper (Hurricane OHKO) -> switch Cresselia/Samurott-Hisui',
    team: 'samu', active: 'Great Tusk', oppActive: 'Pelipper', weather: 'RainDance', turn: 1,
    acceptableIds: ['switch:4', 'switch:5', 'switch:2'],
    forbiddenIds: ['move:4', 'move:1'],
  }),
  makeMovePosition({
    id: 'LF-39', source: 'block4:g27', category: 'setup-punish',
    description: 'Cresselia vs +2 Swords Dance Kingambit -> switch Great Tusk/Zamazenta instead of Calm Mind',
    team: 'samu', active: 'Cresselia', oppActive: 'Kingambit', oppBoosts: { atk: 2 },
    oppRevealedMoves: ['swordsdance', 'kowtowcleave', 'suckerpunch'], turn: 16,
    acceptableIds: ['switch:1', 'switch:6'],
    forbiddenIds: ['move:3', 'move:2'],
  }),
  makeMovePosition({
    id: 'LF-40', source: 'block7:g18', category: 'setup-punish',
    description: 'Cresselia vs Gliscor with Taunt/Toxic/SD pressure -> press Ice Beam instead of passive setup',
    team: 'samu', active: 'Cresselia', oppActive: 'Gliscor', oppRevealedMoves: ['swordsdance', 'toxic'],
    turn: 9, acceptableIds: ['move:2', 'switch:2', 'switch:1'],
    forbiddenIds: ['move:3', 'move:4'],
  }),
];
