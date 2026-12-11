import type {
  ChoiceRequest,
  FieldObservation,
  ObservedPokemon,
  Observation,
  PlayerId,
  RequestPokemon,
  RequestType,
} from './types.js';

interface TrackedPokemon {
  species: string;
  ident: string;
  level: number;
  gender: string;
  hpText: string;
  hpPercent: number;
  status: string;
  fainted: boolean;
  active: boolean;
  boosts: Record<string, number>;
  revealedMoves: Set<string>;
  revealedItem?: string;
  revealedAbility?: string;
  teraType?: string;
  terastallized: boolean;
  hpExact?: number;
  maxHpExact?: number;
}

const HISTORY_LIMIT = 400;

function parseDetails(details: string): { species: string; level: number; gender: string } {
  const parts = details.split(', ');
  let level = 100;
  let gender = '';
  for (const part of parts.slice(1)) {
    if (/^L\d+$/.test(part)) level = Number(part.slice(1));
    else if (part === 'M' || part === 'F') gender = part;
  }
  return { species: parts[0] ?? details, level, gender };
}

function parseCondition(condition: string): {
  hpPercent: number;
  status: string;
  fainted: boolean;
  hpText: string;
  currentHp?: number;
  maxHp?: number;
} {
  const [hpPart = '', statusPart = ''] = condition.split(' ');
  if (hpPart === '0' || condition.includes('fnt')) {
    return { hpPercent: 0, status: statusPart, fainted: true, hpText: condition, currentHp: 0 };
  }
  const [current, max] = hpPart.split('/').map(Number);
  const hpPercent = max && max > 0 ? Math.max(0, Math.min(100, (current! / max) * 100)) : 100;
  const exact = Number.isFinite(current) && Number.isFinite(max) && max! > 0;
  return {
    hpPercent,
    status: statusPart,
    fainted: hpPercent <= 0,
    hpText: condition,
    ...(exact ? { currentHp: current, maxHp: max } : {}),
  };
}

function sideOf(ident: string): PlayerId | null {
  if (ident.startsWith('p1')) return 'p1';
  if (ident.startsWith('p2')) return 'p2';
  return null;
}

function speciesOf(ident: string): string {
  const colon = ident.indexOf(': ');
  return colon >= 0 ? ident.slice(colon + 2) : ident;
}

function toId(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function other(player: PlayerId): PlayerId {
  return player === 'p1' ? 'p2' : 'p1';
}

/**
 * One player's view of a battle: only the protocol lines that player received
 * (public events plus their own private request). Nothing here can see the
 * opponent's hidden sets.
 */
export class PlayerView {
  readonly player: PlayerId;
  turn = 0;
  weather = '';
  terrain = '';
  readonly sideConditions: Record<PlayerId, Set<string>> = { p1: new Set(), p2: new Set() };
  readonly history: string[] = [];
  private readonly tracked = new Map<string, TrackedPokemon>();

  constructor(player: PlayerId) {
    this.player = player;
  }

  private get(player: PlayerId, species: string): TrackedPokemon {
    const key = `${player}:${species}`;
    let mon = this.tracked.get(key);
    if (!mon) {
      mon = {
        species,
        ident: key,
        level: 100,
        gender: '',
        hpText: '100/100',
        hpPercent: 100,
        status: '',
        fainted: false,
        active: false,
        boosts: {},
        revealedMoves: new Set(),
        terastallized: false,
      };
      this.tracked.set(key, mon);
    }
    return mon;
  }

  private onSwitch(player: PlayerId, ident: string, details: string, condition: string): void {
    for (const mon of this.tracked.values()) {
      if (mon.ident.startsWith(`${player}:`)) {
        // Stat stages reset when a Pokemon leaves the active slot.
        if (mon.active) mon.boosts = {};
        mon.active = false;
      }
    }
    const parsed = parseDetails(details);
    const mon = this.get(player, speciesOf(ident));
    mon.ident = `${player}:${speciesOf(ident)}`;
    mon.species = parsed.species;
    mon.level = parsed.level;
    mon.gender = parsed.gender || mon.gender;
    const hp = parseCondition(condition);
    mon.hpText = hp.hpText;
    mon.hpPercent = hp.hpPercent;
    mon.status = hp.status;
    mon.fainted = hp.fainted;
    mon.active = true;
    // Own-side switch conditions are exact cur/max; opponent ones are percentages.
    if (player === this.player && hp.maxHp !== undefined) {
      mon.maxHpExact = hp.maxHp;
      mon.hpExact = hp.currentHp;
    }
  }

  private updateHp(ident: string, condition: string): void {
    const player = sideOf(ident);
    if (!player) return;
    const mon = this.get(player, speciesOf(ident));
    const hp = parseCondition(condition);
    mon.hpText = hp.hpText;
    mon.hpPercent = hp.hpPercent;
    if (hp.status) mon.status = hp.status;
    // Exact cur/max only exists on this player's own stream lines.
    if (player === this.player && hp.maxHp !== undefined) {
      mon.maxHpExact = hp.maxHp;
      mon.hpExact = hp.currentHp;
    } else if (player === this.player && hp.fainted) {
      mon.hpExact = 0; // retain any previously observed maximum
    }
    if (hp.fainted) {
      mon.fainted = true;
      mon.active = false;
    }
  }

  /** Apply one public/private protocol line. */
  apply(line: string): void {
    this.history.push(line);
    if (this.history.length > HISTORY_LIMIT) this.history.shift();

    const parts = line.split('|');
    const tag = parts[1] ?? '';
    switch (tag) {
      case 'turn':
        this.turn = Number(parts[2] ?? 0);
        return;
      case 'poke': {
        const player = sideOf(parts[2] ?? '');
        if (!player) return;
        const parsed = parseDetails(parts[3] ?? '');
        const mon = this.get(player, parsed.species);
        mon.level = parsed.level;
        mon.gender = parsed.gender;
        return;
      }
      case 'switch':
      case 'drag':
      case 'replace': {
        const ident = parts[2] ?? '';
        const player = sideOf(ident);
        if (!player) return;
        this.onSwitch(player, ident, parts[3] ?? '', parts[4] ?? '100/100');
        return;
      }
      case 'detailschange': {
        const ident = parts[2] ?? '';
        const player = sideOf(ident);
        if (!player) return;
        const parsed = parseDetails(parts[3] ?? '');
        const mon = this.get(player, speciesOf(ident));
        mon.species = parsed.species;
        mon.level = parsed.level;
        return;
      }
      case '-damage':
      case '-heal':
      case '-sethp':
        this.updateHp(parts[2] ?? '', parts[3] ?? '');
        return;
      case 'faint': {
        const ident = parts[2] ?? '';
        const player = sideOf(ident);
        if (!player) return;
        const mon = this.get(player, speciesOf(ident));
        mon.fainted = true;
        mon.hpPercent = 0;
        mon.hpText = '0 fnt';
        mon.active = false;
        mon.boosts = {};
        if (player === this.player) mon.hpExact = 0;
        return;
      }
      case '-status': {
        const ident = parts[2] ?? '';
        const player = sideOf(ident);
        if (!player) return;
        this.get(player, speciesOf(ident)).status = parts[3] ?? '';
        return;
      }
      case '-curestatus': {
        const ident = parts[2] ?? '';
        const player = sideOf(ident);
        if (!player) return;
        this.get(player, speciesOf(ident)).status = '';
        return;
      }
      case '-boost':
      case '-unboost':
      case '-setboost': {
        const ident = parts[2] ?? '';
        const player = sideOf(ident);
        if (!player) return;
        const stat = parts[3] ?? '';
        const amount = Number(parts[4] ?? 1) * (tag === '-unboost' ? -1 : 1);
        const mon = this.get(player, speciesOf(ident));
        mon.boosts[stat] = tag === '-setboost' ? amount : (mon.boosts[stat] ?? 0) + amount;
        return;
      }
      case '-clearboost': {
        const player = sideOf(parts[2] ?? '');
        if (player) this.get(player, speciesOf(parts[2] ?? '')).boosts = {};
        return;
      }
      case '-item': {
        const ident = parts[2] ?? '';
        const player = sideOf(ident);
        if (player) this.get(player, speciesOf(ident)).revealedItem = parts[3];
        return;
      }
      case '-enditem': {
        const ident = parts[2] ?? '';
        const player = sideOf(ident);
        if (player) this.get(player, speciesOf(ident)).revealedItem ??= parts[3];
        return;
      }
      case '-ability': {
        const ident = parts[2] ?? '';
        const player = sideOf(ident);
        if (player) this.get(player, speciesOf(ident)).revealedAbility = parts[3];
        return;
      }
      case 'move': {
        const ident = parts[2] ?? '';
        const player = sideOf(ident);
        if (player) this.get(player, speciesOf(ident)).revealedMoves.add(toId(parts[3] ?? ''));
        return;
      }
      case '-terastallize': {
        const ident = parts[2] ?? '';
        const player = sideOf(ident);
        if (player) {
          const mon = this.get(player, speciesOf(ident));
          mon.terastallized = true;
          mon.teraType = parts[3];
        }
        return;
      }
      case '-weather':
        this.weather = parts[2] === 'none' ? '' : (parts[2] ?? '');
        return;
      case '-fieldstart':
        if ((parts[2] ?? '').includes('Terrain')) this.terrain = (parts[2] ?? '').replace('move: ', '');
        return;
      case '-fieldend':
        this.terrain = '';
        return;
      case '-sidestart':
      case '-sideend': {
        const player = sideOf(parts[2] ?? '');
        if (!player) return;
        const condition = (parts[3] ?? '').replace('move: ', '');
        if (tag === '-sidestart') this.sideConditions[player].add(condition);
        else this.sideConditions[player].delete(condition);
        return;
      }
      default:
        return;
    }
  }

  /** Merge the private request data for this player's own team. */
  applyRequest(request: ChoiceRequest): void {
    for (const pokemon of request.side?.pokemon ?? []) {
      this.mergeOwn(pokemon);
    }
  }

  private mergeOwn(pokemon: RequestPokemon): void {
    const parsed = parseDetails(pokemon.details);
    const mon = this.get(this.player, speciesOf(pokemon.ident));
    mon.species = parsed.species;
    mon.level = parsed.level;
    mon.gender = parsed.gender || mon.gender;
    const hp = parseCondition(pokemon.condition);
    mon.hpText = hp.hpText;
    mon.hpPercent = hp.hpPercent;
    if (hp.maxHp !== undefined) {
      mon.maxHpExact = hp.maxHp;
      mon.hpExact = hp.currentHp;
    } else if (hp.fainted) {
      mon.hpExact = 0; // `0 fnt` carries no maximum; retain the observed one
    }
    mon.status = hp.status || mon.status;
    mon.fainted = hp.fainted;
    mon.active = pokemon.active;
    mon.teraType = pokemon.teraType;
    mon.terastallized = Boolean(pokemon.terastallized);
    (mon as TrackedPokemon & { request?: RequestPokemon }).request = pokemon;
    for (const move of pokemon.moves ?? []) mon.revealedMoves.add(move);
    if (pokemon.item) mon.revealedItem = pokemon.item;
    if (pokemon.ability) mon.revealedAbility = pokemon.ability;
  }

  private toObserved(mon: TrackedPokemon, own: boolean): ObservedPokemon {
    const request = (mon as TrackedPokemon & { request?: RequestPokemon }).request;
    const observed: ObservedPokemon = {
      ident: mon.ident,
      species: mon.species,
      level: mon.level,
      gender: mon.gender,
      hpPercent: Math.round(mon.hpPercent * 10) / 10,
      hpText: mon.hpText,
      status: mon.status,
      fainted: mon.fainted,
      active: mon.active,
      boosts: { ...mon.boosts },
      revealedMoves: [...mon.revealedMoves],
      terastallized: mon.terastallized,
    };
    if (mon.revealedItem) observed.revealedItem = mon.revealedItem;
    if (mon.revealedAbility) observed.revealedAbility = mon.revealedAbility;
    // Tera type is public once the Pokemon actually Terastallizes.
    if (own || mon.terastallized) observed.teraType = mon.teraType;
    if (own && mon.hpExact !== undefined) observed.hp = mon.hpExact;
    if (own && mon.maxHpExact !== undefined) observed.maxHp = mon.maxHpExact;
    if (own && request) {
      observed.moves = request.moves;
      observed.item = request.item;
      observed.ability = request.ability;
      observed.stats = request.stats;
    }
    return observed;
  }

  private mons(player: PlayerId, own: boolean): ObservedPokemon[] {
    return [...this.tracked.values()]
      .filter(mon => mon.ident.startsWith(`${player}:`))
      .map(mon => this.toObserved(mon, own));
  }

  /** What this player has seen of one side (used by replay inference). */
  snapshot(player: PlayerId): ObservedPokemon[] {
    return this.mons(player, false);
  }

  field(): FieldObservation {
    return {
      weather: this.weather,
      terrain: this.terrain,
      sides: {
        p1: [...this.sideConditions.p1],
        p2: [...this.sideConditions.p2],
      },
    };
  }

  observe(params: {
    battleId: string;
    format: string;
    request: ChoiceRequest;
    requestType: RequestType;
  }): Observation {
    this.applyRequest(params.request);
    const self = this.mons(this.player, true);
    const opponent = this.mons(other(this.player), false);
    return {
      battleId: params.battleId,
      turn: this.turn,
      player: this.player,
      format: params.format,
      requestType: params.requestType,
      self: { active: self.filter(mon => mon.active), bench: self.filter(mon => !mon.active), roster: self },
      opponent: { active: opponent.filter(mon => mon.active), revealed: opponent },
      field: this.field(),
      history: [...this.history],
    };
  }
}
