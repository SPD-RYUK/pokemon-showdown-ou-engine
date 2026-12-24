import type { PlayerId } from '../engine/types.js';

export interface UsagePriorEntry {
  items?: Record<string, number>;
  abilities?: Record<string, number>;
  moves?: Record<string, number>;
  tera?: Record<string, number>;
  evs?: Array<{ value: string; probability: number }>;
}

/** Per-species distributions over the things a replay does not reveal. */
export type UsagePrior = Record<string, UsagePriorEntry>;

export interface UnknownEstimate {
  field: 'item' | 'ability' | 'move' | 'evs' | 'tera';
  candidates: Array<{ value: string; probability: number }>;
  /** Where the distribution came from: `usage-prior` or `unknown`. */
  source: string;
}

export interface InferredSet {
  species: string;
  /** Nickname bound to this slot at switch-in, when the log reveals one. */
  nickname?: string;
  /**
   * True when species or set attribution could not be fully identified from
   * the spectator log: the slot was first seen through ident-only events
   * (species never confirmed by a switch/poke line), or the Pokemon was
   * Transformed at some point (copied moves are not credited to it).
   */
  uncertainAttribution?: boolean;
  revealedMoves: string[];
  item?: string;
  ability?: string;
  teraType?: string;
  status: string;
  hpPercent: number;
  unknowns: UnknownEstimate[];
}

export interface InferenceCoverage {
  pokemonSeen: number;
  itemsRevealed: number;
  abilitiesRevealed: number;
  movesRevealed: number;
  teraRevealed: number;
  itemUnknown: number;
  abilityUnknown: number;
  moveSlotsUnknown: number;
  evsUnknown: number;
}

export interface InferredReplay {
  p1: InferredSet[];
  p2: InferredSet[];
  winner: string | null;
  coverage: InferenceCoverage;
}

function toId(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function distribution(values: Record<string, number> | undefined, exclude: Set<string>): Array<{ value: string; probability: number }> {
  if (!values) return [];
  const entries = Object.entries(values).filter(([value]) => !exclude.has(toId(value)));
  const total = entries.reduce((sum, [, weight]) => sum + weight, 0);
  if (total <= 0) return [];
  return entries
    .map(([value, weight]) => ({ value, probability: weight / total }))
    .sort((a, b) => b.probability - a.probability);
}

function emptyCoverage(): InferenceCoverage {
  return {
    pokemonSeen: 0,
    itemsRevealed: 0,
    abilitiesRevealed: 0,
    movesRevealed: 0,
    teraRevealed: 0,
    itemUnknown: 0,
    abilityUnknown: 0,
    moveSlotsUnknown: 0,
    evsUnknown: 0,
  };
}

// ---------------------------------------------------------------------------
// Private spectator-log tracker.
//
// This deliberately does NOT reuse PlayerView: PlayerView keys preview
// (`|poke|`) slots by species but switch-in slots by nickname, so any
// nicknamed Pokemon is counted twice (once per key) and can hallucinate
// 7+ Pokemon per seat. Live policy behaviour is unchanged; the fix is
// scoped to replay inference.
//
// Attribution model for a spectator log:
// - Each `|poke|` line creates one roster slot, in preview order.
// - `|switch|`/`|drag|` lines carry both nickname (ident) and species
//   (details), so they bind the nickname to a slot: an existing slot with
//   the same nickname+species (re-entry accumulates reveals), else the
//   earliest still-unbound preview slot of that species, else a new slot
//   (log fragment without preview). Later ident-only events (moves, items,
//   abilities, Tera) resolve through the active binding at that position
//   (p1a/p1b/...), so doubles slots stay independent.
// - Same nickname, different species (swapped collision): the switch line
//   binds the nickname to the new species' slot and subsequent events
//   follow that binding; reveals from the earlier stint stay on its slot.
//   A later re-entry of the first species rebinds by nickname+species.
// - Ident-only events seen before any switch line (mid-battle fragment)
//   create a placeholder slot keyed by nickname with
//   `uncertainAttribution`; a later switch line confirms its species.
// - Coverage counts only these slots: preview roster plus any switch-in
//   absent from preview. No phantom preview/switch duplicates are created.
// ---------------------------------------------------------------------------

interface TrackedSet {
  species: string;
  previewSpecies?: string;
  nickname?: string;
  revealedMoves: Set<string>;
  revealedItem?: string;
  revealedAbility?: string;
  teraType?: string;
  terastallized: boolean;
  status: string;
  hpPercent: number;
  fainted: boolean;
  activePosition?: string;
  fromPreview: boolean;
  speciesConfirmed: boolean;
  transformed: boolean;
  transformedEver: boolean;
}

interface ParsedIdent {
  player: PlayerId;
  /** Position key including slot letter, e.g. `p1a`, `p1b`, or bare `p1`. */
  position: string;
  nickname: string;
}

function parseIdent(ident: string): ParsedIdent | null {
  const match = /^(p[12])([a-d]?)(?::\s?(.*))?$/.exec(ident.trim());
  if (!match) return null;
  return {
    player: match[1] as PlayerId,
    position: `${match[1]}${match[2] ?? ''}`,
    nickname: (match[3] ?? '').trim(),
  };
}

function parseDetails(details: string): { species: string; teraType?: string } {
  const parts = details.split(',');
  const species = (parts[0] ?? details).trim();
  const teraPart = parts.map(part => part.trim()).find(part => part.startsWith('tera:'));
  return {
    species,
    ...(teraPart ? { teraType: teraPart.slice('tera:'.length) } : {}),
  };
}

function parseCondition(condition: string): { hpPercent: number; status: string; fainted: boolean } {
  const tokens = condition.trim().split(/\s+/).filter(Boolean);
  const hpPart = tokens[0] ?? '';
  const statusToken = tokens[1] ?? '';
  const status = statusToken === 'fnt' ? '' : statusToken;
  if (hpPart === '0' || condition.includes('fnt')) {
    return { hpPercent: 0, status, fainted: true };
  }
  const [currentRaw = '', maxRaw = ''] = hpPart.split('/');
  const current = Number(currentRaw);
  const max = Number(maxRaw);
  if (!Number.isFinite(current) || !Number.isFinite(max) || max <= 0) {
    return { hpPercent: 100, status, fainted: false };
  }
  const hpPercent = Math.max(0, Math.min(100, (current / max) * 100));
  return { hpPercent, status, fainted: hpPercent <= 0 };
}

/**
 * Species identity for preview matching. Exact ids match first; otherwise a
 * base-form normalization absorbs forme suffixes (`Rotom-Wash` previews as
 * the switch-in species `Rotom` base, `Aegislash-Shield` as `Aegislash`)
 * and Mega prefixes/suffixes (`Mega Charizard X` previews as `Charizard`).
 * Identical nickname+species re-entries are indistinguishable from a second
 * identical Pokemon on a spectator log; binding follows preview order and
 * the usual species-clause assumption that one species appears once a team.
 */
function normalizedSpeciesId(species: string): string {
  if (species.includes('-')) return toId(species.split('-')[0] ?? species);
  let id = toId(species);
  if (id.startsWith('mega')) {
    id = id.slice('mega'.length).replace(/(x|y|mega)$/, '');
  }
  return id;
}

function speciesMatch(a: string, b: string): boolean {
  return toId(a) === toId(b) || normalizedSpeciesId(a) === normalizedSpeciesId(b);
}

function newTrackedSet(species: string, options: Partial<TrackedSet> = {}): TrackedSet {
  return {
    species,
    revealedMoves: new Set(),
    terastallized: false,
    status: '',
    hpPercent: 100,
    fainted: false,
    fromPreview: false,
    speciesConfirmed: true,
    transformed: false,
    transformedEver: false,
    ...options,
  };
}

class SideTracker {
  readonly slots: TrackedSet[] = [];
  private readonly entryState = new WeakMap<TrackedSet, TrackedSet>();
  private readonly stintMoves = new WeakMap<TrackedSet, Set<string>>();
  private readonly activeByPosition = new Map<string, TrackedSet>();

  private bindActive(slot: TrackedSet, position: string): void {
    if (slot.activePosition && slot.activePosition !== position) {
      this.activeByPosition.delete(slot.activePosition);
    }
    slot.activePosition = position;
    this.activeByPosition.set(position, slot);
  }

  private unbindActive(slot: TrackedSet): void {
    if (slot.activePosition) this.activeByPosition.delete(slot.activePosition);
    slot.activePosition = undefined;
  }

  private applyCondition(slot: TrackedSet, condition: string, mode: 'switch' | 'damage'): void {
    if (!condition || condition.startsWith('[')) return;
    const parsed = parseCondition(condition);
    slot.hpPercent = parsed.hpPercent;
    if (mode === 'switch') {
      slot.status = parsed.status;
      slot.fainted = parsed.fainted;
    } else {
      if (parsed.status) slot.status = parsed.status;
      if (parsed.fainted) slot.fainted = true;
    }
  }

  private noteTera(slot: TrackedSet, teraType: string | undefined): void {
    if (teraType) {
      slot.terastallized = true;
      slot.teraType = teraType;
    }
  }

  /** Resolve an ident-only event to its slot, creating an uncertain placeholder if never seen. */
  private resolveForEvent(parsed: ParsedIdent): TrackedSet {
    if (parsed.position === parsed.player) {
      // Bench updates (including post-faint forme resets) do not occupy an active slot.
      const known = this.slots.find(slot => slot.nickname === parsed.nickname)
        ?? this.slots.find(slot => speciesMatch(slot.species, parsed.nickname));
      if (known) return known;
    }
    const byPosition = this.activeByPosition.get(parsed.position);
    if (byPosition && (byPosition.nickname === parsed.nickname || byPosition.nickname === undefined || !byPosition.speciesConfirmed)) {
      byPosition.nickname ??= parsed.nickname;
      return byPosition;
    }
    const byNickname = this.slots.filter(slot => slot.nickname === parsed.nickname && !slot.fainted);
    const nickSlot = byNickname.find(slot => slot.activePosition === parsed.position)
      ?? byNickname.find(slot => slot.activePosition !== undefined)
      ?? byNickname[0];
    if (nickSlot) {
      this.bindActive(nickSlot, parsed.position);
      return nickSlot;
    }
    const bySpecies = this.slots.find(
      slot => slot.nickname === undefined && !slot.fainted && !slot.activePosition && speciesMatch(slot.species, parsed.nickname),
    );
    if (bySpecies) {
      bySpecies.nickname = parsed.nickname;
      this.bindActive(bySpecies, parsed.position);
      return bySpecies;
    }
    const slot = newTrackedSet(parsed.nickname, {
      nickname: parsed.nickname,
      speciesConfirmed: false,
    });
    this.slots.push(slot);
    this.bindActive(slot, parsed.position);
    return slot;
  }

  private onSwitch(parsed: ParsedIdent, details: string, condition: string): void {
    const { species, teraType } = parseDetails(details);
    const position = parsed.position;
    const previous = this.activeByPosition.get(position);

    const unconfirmed = this.slots.find(
      slot => slot.nickname === parsed.nickname && !slot.speciesConfirmed
        && (slot.activePosition === undefined || slot.activePosition === position),
    );
    const boundMatch = this.slots.find(
      slot => slot.nickname === parsed.nickname && speciesMatch(slot.species, species) && !slot.fainted
        && (slot.activePosition === undefined || slot.activePosition === position),
    );
    const previewMatch = this.slots.find(
      slot => slot.fromPreview && slot.nickname === undefined && !slot.activePosition && !slot.fainted
        && speciesMatch(slot.species, species),
    );
    const faintedMatch = this.slots.find(
      slot => slot.nickname === parsed.nickname && speciesMatch(slot.species, species)
        && (slot.activePosition === undefined || slot.activePosition === position),
    );
    let slot = unconfirmed ?? boundMatch ?? previewMatch ?? faintedMatch;
    if (!slot) {
      slot = newTrackedSet(species);
      this.slots.push(slot);
    }

    if (previous && previous !== slot) {
      previous.transformed = false;
      this.unbindActive(previous);
    }
    this.entryState.set(slot, { ...slot, revealedMoves: new Set(slot.revealedMoves) });
    this.stintMoves.set(slot, new Set());
    slot.species = species;
    slot.speciesConfirmed = true;
    slot.nickname = parsed.nickname;
    slot.fainted = false;
    slot.transformed = false;
    this.bindActive(slot, position);
    this.applyCondition(slot, condition, 'switch');
    this.noteTera(slot, teraType);
  }

  /**
   * `|replace|` reveals the true species of the active Pokemon (Illusion
   * breaking). Reveals accumulated while disguised migrate to the true
   * species' preview slot where identifiable; a disguise slot that matched
   * a real teammate's preview slot reverts to preview-only, and a
   * switch-created disguise slot is removed. If no preview slot can be
   * identified the active slot simply takes the true species in place.
   */
  private onReplace(parsed: ParsedIdent, details: string, condition: string): void {
    const { species, teraType } = parseDetails(details);
    const slot = this.activeByPosition.get(parsed.position)
      ?? this.slots.find(candidate => candidate.nickname === parsed.nickname && candidate.activePosition !== undefined);
    if (!slot) {
      this.onSwitch(parsed, details, condition);
      return;
    }
    if (speciesMatch(slot.species, species)) {
      slot.species = species;
      slot.speciesConfirmed = true;
      slot.nickname = parsed.nickname;
      this.applyCondition(slot, condition, 'switch');
      this.noteTera(slot, teraType);
      return;
    }
    const trueSlot = this.slots.find(
      candidate => candidate !== slot && candidate.fromPreview && !candidate.activePosition && !candidate.fainted
        && candidate.nickname === undefined && speciesMatch(candidate.species, species),
    ) ?? this.slots.find(
      candidate => candidate !== slot && !candidate.activePosition && !candidate.fainted
        && candidate.nickname === parsed.nickname && speciesMatch(candidate.species, species),
    );
    if (!trueSlot) {
      slot.species = species;
      slot.speciesConfirmed = true;
      this.applyCondition(slot, condition, 'switch');
      this.noteTera(slot, teraType);
      return;
    }

    const entry = this.entryState.get(slot);
    for (const move of this.stintMoves.get(slot) ?? slot.revealedMoves) trueSlot.revealedMoves.add(move);
    if (entry?.revealedItem !== slot.revealedItem) trueSlot.revealedItem ??= slot.revealedItem;
    if (entry?.revealedAbility !== slot.revealedAbility) trueSlot.revealedAbility ??= slot.revealedAbility;
    if (slot.terastallized && !entry?.terastallized) this.noteTera(trueSlot, slot.teraType);
    if (!entry?.transformedEver && slot.transformedEver) trueSlot.transformedEver = true;

    if (slot.fromPreview && entry) {
      this.unbindActive(slot);
      Object.assign(slot, entry, {
        activePosition: undefined,
        nickname: entry.nickname,
        revealedItem: entry.revealedItem,
        revealedAbility: entry.revealedAbility,
        teraType: entry.teraType,
      });
    } else {
      this.unbindActive(slot);
      const index = this.slots.indexOf(slot);
      if (index >= 0) this.slots.splice(index, 1);
    }

    trueSlot.species = species;
    trueSlot.speciesConfirmed = true;
    trueSlot.nickname = parsed.nickname;
    trueSlot.fainted = false;
    trueSlot.transformed = false;
    this.bindActive(trueSlot, parsed.position);
    this.applyCondition(trueSlot, condition, 'switch');
    this.noteTera(trueSlot, teraType);
  }

  noteEffect(holder: ParsedIdent, field: 'item' | 'ability', value: string): void {
    const slot = this.resolveForEvent(holder);
    if (field === 'item') slot.revealedItem ??= value;
    else if (!slot.transformed) slot.revealedAbility ??= value;
  }

  apply(line: string): void {
    const parts = line.split('|');
    const tag = parts[1] ?? '';
    switch (tag) {
      case 'poke': {
        const { species } = parseDetails(parts[3] ?? '');
        if (species) {
          this.slots.push(newTrackedSet(species, {
            previewSpecies: species,
            fromPreview: true,
          }));
        }
        return;
      }
      case 'switch':
      case 'drag': {
        const parsed = parseIdent(parts[2] ?? '');
        if (parsed) this.onSwitch(parsed, parts[3] ?? '', parts[4] ?? '');
        return;
      }
      case 'replace': {
        const parsed = parseIdent(parts[2] ?? '');
        if (parsed) this.onReplace(parsed, parts[3] ?? '', parts[4] ?? '');
        return;
      }
      case 'detailschange': {
        const parsed = parseIdent(parts[2] ?? '');
        if (!parsed) return;
        const { species, teraType } = parseDetails(parts[3] ?? '');
        const slot = this.resolveForEvent(parsed);
        if (species) {
          slot.species = species;
          slot.speciesConfirmed = true;
        }
        this.applyCondition(slot, parts[4] ?? '', 'damage');
        this.noteTera(slot, teraType);
        return;
      }
      case '-mega': {
        const parsed = parseIdent(parts[2] ?? '');
        if (!parsed) return;
        const slot = this.resolveForEvent(parsed);
        if (parts[3]) {
          slot.species = parts[3];
          slot.speciesConfirmed = true;
        }
        return;
      }
      case 'move': {
        const parsed = parseIdent(parts[2] ?? '');
        if (!parsed) return;
        const slot = this.resolveForEvent(parsed);
        // A Transformed Pokemon uses the target's moves; those reveals
        // belong to the copied Pokemon's set, not this slot's.
        const move = toId(parts[3] ?? '');
        if (!slot.transformed && move && move !== 'struggle' && !parts.some(field => field.startsWith('[from] '))) {
          slot.revealedMoves.add(move);
          this.stintMoves.get(slot)?.add(move);
        }
        return;
      }
      case '-transform': {
        const parsed = parseIdent(parts[2] ?? '');
        if (!parsed) return;
        const slot = this.resolveForEvent(parsed);
        slot.transformed = true;
        slot.transformedEver = true;
        return;
      }
      case '-item': {
        const parsed = parseIdent(parts[2] ?? '');
        if (parsed) this.resolveForEvent(parsed).revealedItem = parts[3];
        return;
      }
      case '-enditem': {
        const parsed = parseIdent(parts[2] ?? '');
        if (parsed) {
          const slot = this.resolveForEvent(parsed);
          slot.revealedItem ??= parts[3];
        }
        return;
      }
      case '-ability': {
        const parsed = parseIdent(parts[2] ?? '');
        if (parsed) this.resolveForEvent(parsed).revealedAbility = parts[3];
        return;
      }
      case '-terastallize': {
        const parsed = parseIdent(parts[2] ?? '');
        if (parsed) this.noteTera(this.resolveForEvent(parsed), parts[3]);
        return;
      }
      case '-damage':
      case '-heal':
      case '-sethp': {
        const parsed = parseIdent(parts[2] ?? '');
        if (parsed) this.applyCondition(this.resolveForEvent(parsed), parts[3] ?? '', 'damage');
        return;
      }
      case '-status': {
        const parsed = parseIdent(parts[2] ?? '');
        if (parsed) this.resolveForEvent(parsed).status = parts[3] ?? '';
        return;
      }
      case '-curestatus': {
        const parsed = parseIdent(parts[2] ?? '');
        if (parsed) this.resolveForEvent(parsed).status = '';
        return;
      }
      case 'faint': {
        const parsed = parseIdent(parts[2] ?? '');
        if (!parsed) return;
        const slot = this.resolveForEvent(parsed);
        slot.fainted = true;
        slot.hpPercent = 0;
        slot.transformed = false;
        this.unbindActive(slot);
        return;
      }
      default:
        return;
    }
  }
}

function inferSet(mon: TrackedSet, prior: UsagePrior): InferredSet {
  const entry = prior[toId(mon.species)];
  // One apparent identity can span an unbroken Illusion and its real teammate.
  // Preserve those events in the log; none of the conflicting moves is a reliable set label.
  const conflictingMoves = mon.revealedMoves.size > 4;
  const revealed = conflictingMoves ? new Set<string>() : mon.revealedMoves;
  const unknowns: UnknownEstimate[] = [];

  if (mon.revealedItem) {
    // Item is known; nothing to estimate.
  } else {
    const candidates = distribution(entry?.items, new Set());
    unknowns.push({ field: 'item', candidates, source: candidates.length ? 'usage-prior' : 'unknown' });
  }

  if (!mon.revealedAbility) {
    const candidates = distribution(entry?.abilities, new Set());
    unknowns.push({ field: 'ability', candidates, source: candidates.length ? 'usage-prior' : 'unknown' });
  }

  const missingMoveSlots = Math.max(0, 4 - revealed.size);
  if (missingMoveSlots > 0) {
    const candidates = distribution(entry?.moves, revealed);
    unknowns.push({ field: 'move', candidates, source: candidates.length ? 'usage-prior' : 'unknown' });
  }

  if (!mon.terastallized) {
    const candidates = distribution(entry?.tera, new Set());
    unknowns.push({ field: 'tera', candidates, source: candidates.length ? 'usage-prior' : 'unknown' });
  }

  const evs = entry?.evs ?? [];
  unknowns.push({ field: 'evs', candidates: evs, source: evs.length ? 'usage-prior' : 'unknown' });

  const uncertainAttribution = !mon.speciesConfirmed || mon.transformedEver || conflictingMoves;
  return {
    species: mon.species,
    ...(mon.nickname ? { nickname: mon.nickname } : {}),
    ...(uncertainAttribution ? { uncertainAttribution } : {}),
    revealedMoves: [...revealed],
    ...(mon.revealedItem ? { item: mon.revealedItem } : {}),
    ...(mon.revealedAbility ? { ability: mon.revealedAbility } : {}),
    ...(mon.teraType ? { teraType: mon.teraType } : {}),
    status: mon.status,
    hpPercent: mon.hpPercent,
    unknowns,
  };
}

/**
 * Reconstruct what a replay actually reveals for both sides.
 *
 * Species at preview are observed; unrevealed items, abilities, moves, Tera
 * types and EV spreads stay unknown and are only distributed when a prior
 * (usage statistics or compatible published sets) is supplied. A Pokemon's
 * Tera type is known only once it terastallizes (`-terastallize` or a
 * `tera:` details token); otherwise it remains a `tera` unknown.
 *
 * Attribution follows the private tracker above: preview slots are bound
 * to nicknames at switch-in by species, ident-only events resolve through
 * the active position binding, and coverage counts only observed roster
 * slots (preview plus any switch-in absent from preview).
 *
 * Documented uncertainty: an Illusion that never breaks cannot be
 * identified beyond its disguise from a spectator log (its reveals stay on
 * the disguise slot, still counted once); a `|replace|` break migrates
 * those reveals to the true species where a preview slot identifies it.
 * Transformed Pokemon are not credited with copied moves. Ident-only
 * first sightings keep the nickname as a placeholder species flagged via
 * `uncertainAttribution` until a switch line confirms the species.
 */
export function inferSets(log: string, prior: UsagePrior = {}): InferredReplay {
  const sides: Record<PlayerId, SideTracker> = { p1: new SideTracker(), p2: new SideTracker() };
  let winner: string | null = null;
  for (const rawLine of log.split('\n')) {
    const line = rawLine.replace(/\r$/, '');
    if (!line) continue;
    if (line.startsWith('|win|')) winner = line.slice(5);
    const parts = line.split('|');
    if (parts[1] === 'poke') {
      const side = parts[2] === 'p1' ? 'p1' : parts[2] === 'p2' ? 'p2' : null;
      if (side) sides[side].apply(line);
      continue;
    }
    const parsed = parts[2] ? parseIdent(parts[2]) : null;
    const target = parsed?.player ?? (parts[2] === 'p1' ? 'p1' : parts[2] === 'p2' ? 'p2' : null);
    if (target) sides[target].apply(line);
    if (parts[1]?.startsWith('-')) {
      const effect = parts.find(field => /^\[from\] (item|ability): /.test(field));
      const match = effect?.match(/^\[from\] (item|ability): (.+)$/);
      const owner = parts.find(field => field.startsWith('[of] '));
      const holder = owner ? parseIdent(owner.slice(5)) : parsed;
      // An item revealed by Frisk belongs to the target. Without an explicit
      // owner the ability itself cannot be attributed to that target.
      if (match && holder && (owner || !(match[1] === 'ability' && parts[1] === '-item'))) sides[holder.player].noteEffect(holder, match[1] as 'item' | 'ability', match[2]!);
    }
  }

  const p1 = sides.p1.slots.map(mon => inferSet(mon, prior));
  const p2 = sides.p2.slots.map(mon => inferSet(mon, prior));

  const coverage = emptyCoverage();
  for (const set of [...p1, ...p2]) {
    coverage.pokemonSeen++;
    if (set.item) coverage.itemsRevealed++;
    else coverage.itemUnknown++;
    if (set.ability) coverage.abilitiesRevealed++;
    else coverage.abilityUnknown++;
    coverage.movesRevealed += set.revealedMoves.length;
    coverage.moveSlotsUnknown += Math.max(0, 4 - set.revealedMoves.length);
    if (set.teraType) coverage.teraRevealed++;
    coverage.evsUnknown++;
  }

  return { p1, p2, winner, coverage };
}
