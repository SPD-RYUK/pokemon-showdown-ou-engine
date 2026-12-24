import type { Team } from './validate.js';

export type PlayerId = 'p1' | 'p2';
export type Winner = PlayerId | 'tie' | null;
export type RequestType = 'team' | 'move' | 'switch' | 'wait';

// ---------------------------------------------------------------------------
// Showdown request shape (the subset this engine relies on)
// ---------------------------------------------------------------------------

export interface RequestMove {
  move: string;
  id: string;
  pp: number;
  maxpp: number;
  target: string;
  disabled?: boolean | string;
}

export interface RequestActive {
  moves?: RequestMove[];
  canTerastallize?: string | false;
  trapped?: boolean;
  maybeTrapped?: boolean;
}

export interface RequestPokemon {
  ident: string;
  details: string;
  condition: string;
  active: boolean;
  stats?: Record<string, number>;
  moves?: string[];
  baseAbility?: string;
  ability?: string;
  item?: string;
  teraType?: string;
  terastallized?: string;
  reviving?: boolean;
}

export interface ChoiceRequest {
  wait?: boolean;
  teamPreview?: boolean;
  forceSwitch?: boolean[];
  active?: RequestActive[];
  side?: { id: string; name: string; pokemon: RequestPokemon[] };
  rqid?: number;
}

// ---------------------------------------------------------------------------
// Policy interface
// ---------------------------------------------------------------------------

export interface LegalAction {
  /** Stable id, e.g. `move:1`, `move:1:tera`, `switch:3`, `team:2`, `wait`. */
  id: string;
  kind: 'move' | 'switch' | 'team' | 'pass' | 'wait';
  /** Exact choice string written to the player stream (empty for wait). */
  choice: string;
  /** Human-readable description. */
  label: string;
  /** Move id for move actions, e.g. `headlongrush`. */
  moveId?: string;
  /** 1-based index into the request's move list or side.pokemon list. */
  targetIndex?: number;
  /** Whether this action Terastallizes. */
  tera?: boolean;
}

export interface ObservedPokemon {
  ident: string;
  species: string;
  level: number;
  gender: string;
  /** 0..100 estimate parsed from the condition string. */
  hpPercent: number;
  /** Raw condition, e.g. `73/100 par` or `0 fnt`. */
  hpText: string;
  status: string;
  fainted: boolean;
  active: boolean;
  boosts: Record<string, number>;
  /** Moves revealed in public events (opponent side). */
  revealedMoves: string[];
  revealedItem?: string;
  /** Public removal since the last observed acquisition. */
  itemRemoved?: boolean;
  revealedAbility?: string;
  /** Active battle volatiles observed publicly (e.g. substitute, taunt, encore, saltcure). */
  volatiles?: string[];
  /** Active Protosynthesis / Quark Drive boosted stat (e.g. 'spe', 'atk', 'spa'). */
  protoStat?: string;
  /** Confirmed Choice-item move lock ID for the current switch-in. */
  choiceLock?: string;
  /** Confirmed Encore-locked move ID for the current switch-in. */
  encoredMove?: string;
  /** Only populated for the observing player's own team. */
  teraType?: string;
  terastallized: boolean;
  /** Exact current HP from the private request (own side only). */
  requestSlot?: number;
  /** Optional own active request data for offline feature extraction only. */
  movePP?: Array<Pick<RequestMove, 'id' | 'pp' | 'maxpp'>>;
  hp?: number;
  /** Exact maximum HP from the private request (own side only). */
  maxHp?: number;
  moves?: string[];
  item?: string;
  ability?: string;
  stats?: Record<string, number>;
}

export interface FieldObservation {
  weather: string;
  terrain: string;
  sides: Record<PlayerId, string[]>;
  trickRoom?: boolean;
  trickRoomTurns?: number;
  weatherTurns?: number;
  terrainTurns?: number;
  sideDurations?: Record<PlayerId, Record<string, number>>;
}

export interface Observation {
  battleId: string;
  turn: number;
  player: PlayerId;
  format: string;
  requestType: RequestType;
  self: { active: ObservedPokemon[]; bench: ObservedPokemon[]; roster: ObservedPokemon[] };
  opponent: { active: ObservedPokemon[]; revealed: ObservedPokemon[] };
  field: FieldObservation;
  /** Player-visible protocol lines, oldest first (capped). */
  history: string[];
}

export interface Policy {
  readonly id: string;
  readonly version: string;
  choose(
    observation: Observation,
    legalActions: LegalAction[],
    options?: { signal?: AbortSignal },
  ): LegalAction | Promise<LegalAction>;
}

export interface PolicyFactory {
  readonly id: string;
  readonly version: string;
  create(seed: number): Policy;
}

// ---------------------------------------------------------------------------
// Battles
// ---------------------------------------------------------------------------

export interface BattlePlayerConfig {
  name: string;
  team: Team;
  policy: Policy;
}

export interface BattleConfig {
  /** Opt in to request PP for offline observation collection. */
  includeMovePP?: boolean;
  id: string;
  format: string;
  seed: [number, number, number, number];
  p1: BattlePlayerConfig;
  p2: BattlePlayerConfig;
}

export interface AcceptedChoice {
  rqid: number;
  requestType: RequestType;
  turn: number;
  actionId: string;
  choice: string;
}

export interface RejectedChoice {
  rqid: number;
  turn: number;
  actionId: string;
  choice: string;
  error: string;
}

export interface BattleResult {
  id: string;
  format: string;
  seed: [number, number, number, number];
  winner: Winner;
  turns: number;
  choices: Record<PlayerId, AcceptedChoice[]>;
  rejected: Record<PlayerId, RejectedChoice[]>;
  /** Count of no-write wait requests handled per player. */
  waits: Record<PlayerId, number>;
  /** Public protocol log, useful for replay inspection. */
  log: string[];
}
