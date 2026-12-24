/**
 * Qualification-Aware Hybrid Showdown/Rust Search Router (Workstream C).
 *
 * - Authoritative battle environment: pinned Pokémon Showdown (`pokemon-showdown@0.11.11`).
 * - Primary search teacher: belief-sampled custom Rust DUCT MCTS (`rust-mcts`)
 *   when every sampled world is `searchTargetQualified === true`.
 * - Fail-closed fallback teacher: information-safe Showdown MCTS (`showdown-mcts`)
 *   whenever any sampled world hits an unsupported mechanic (`UNKNOWNITEM`,
 *   `BOOSTERENERGY`, `ZOROARK`, `SUBSTITUTE`) or Rust worker error.
 * - Never silently prunes unsupported actions or converts them into artificial losses.
 * - Preserves independent `policyMask`, `valueMask`, and `replyMask` metadata.
 */
import { deriveBattleSeed, Prng } from '../engine/prng.js';
import type { LegalAction, Observation, Policy } from '../engine/types.js';
import { createMcts, type MctsPolicy } from './mcts.js';
import { positionalHeuristic } from './positional.js';
import {
  DEFAULT_RUST_CUSTOM_BIN,
  battleToPokeState,
  matchRustActionToLegal,
  type RustActionEntry,
} from './rust-mcts.js';
import { buildSearchPosition } from './search-position.js';
import { sampleOpponentTeams } from './search-sets.js';
import { SIMULATOR_SEARCH_PRIOR } from './search.js';
import { runRustTasks } from '../../scripts/rust-trial.js';

export interface HybridDecisionMeta {
  environmentEngine: 'pokemon-showdown@0.11.11';
  teacherEngine: 'rust-mcts' | 'showdown-mcts' | 'heuristic' | 'only-legal';
  teacherVersion: string;
  searchTargetQualified: boolean;
  fallbackReason: string | null;
  policyMask: 0 | 1;
  valueMask: 0 | 1;
  replyMask: 0 | 1;
  completedSimulations: number;
}

export interface HybridSearchOptions {
  binaryPath?: string;
  worlds?: number;
  rustIterations?: number;
  showdownNodes?: number;
  maxTimeMs?: number;
  /**
   * Default `false`: while the mandatory Rust engine fidelity gate is FAIL,
   * Rust-generated policy targets are masked (`policyMask: 0`) so they cannot
   * enter neural training datasets.
   */
  allowRustPolicyTargets?: boolean;
}

export class HybridSearchPolicy implements Policy {
  readonly id = 'hybrid-search';
  readonly version = '1.0.0';

  lastMeta: HybridDecisionMeta | null = null;
  rustDecisions = 0;
  showdownFallbackDecisions = 0;

  private readonly rng: Prng;
  private readonly binaryPath: string;
  private readonly worlds: number;
  private readonly rustIterations: number;
  private readonly showdownNodes: number;
  private readonly maxTimeMs: number;
  private readonly allowRustPolicyTargets: boolean;
  private readonly showdownFallback: MctsPolicy;
  private readonly heuristicFallback: Policy;

  constructor(seed: number, options: HybridSearchOptions = {}) {
    this.rng = new Prng(seed);
    this.binaryPath = options.binaryPath ?? DEFAULT_RUST_CUSTOM_BIN;
    this.worlds = Math.min(16, Math.max(1, Math.floor(options.worlds ?? 4)));
    this.rustIterations = Math.max(16, Math.floor(options.rustIterations ?? 250));
    this.showdownNodes = Math.max(8, Math.floor(options.showdownNodes ?? 32));
    this.maxTimeMs = Math.max(20, Math.floor(options.maxTimeMs ?? 250));
    this.allowRustPolicyTargets = options.allowRustPolicyTargets ?? false;
    this.showdownFallback = createMcts(seed ^ 0x3333, {
      worlds: this.worlds,
      nodes: this.showdownNodes,
      maxDepth: 3,
    });
    this.heuristicFallback = positionalHeuristic.create(seed ^ 0x7777);
  }

  async choose(observation: Observation, legalActions: LegalAction[]): Promise<LegalAction> {
    if (legalActions.length === 0) throw new Error('HybridSearchPolicy: no legal actions');

    if (legalActions.length === 1) {
      this.lastMeta = {
        environmentEngine: 'pokemon-showdown@0.11.11',
        teacherEngine: 'only-legal',
        teacherVersion: '1.0.0',
        searchTargetQualified: true,
        fallbackReason: null,
        policyMask: 0,
        valueMask: 1,
        replyMask: 0,
        completedSimulations: 0,
      };
      return legalActions[0]!;
    }

    if (observation.requestType !== 'move' || !observation.opponent.active[0]) {
      this.lastMeta = {
        environmentEngine: 'pokemon-showdown@0.11.11',
        teacherEngine: 'heuristic',
        teacherVersion: this.heuristicFallback.version,
        searchTargetQualified: false,
        fallbackReason: `non-move-request:${observation.requestType}`,
        policyMask: 0,
        valueMask: 1,
        replyMask: 0,
        completedSimulations: 0,
      };
      return await this.heuristicFallback.choose(observation, legalActions);
    }

    const fallbackToShowdown = async (reason: string): Promise<LegalAction> => {
      this.showdownFallbackDecisions++;
      const chosen = await this.showdownFallback.choose(observation, legalActions);
      this.lastMeta = {
        environmentEngine: 'pokemon-showdown@0.11.11',
        teacherEngine: 'showdown-mcts',
        teacherVersion: this.showdownFallback.version,
        searchTargetQualified: false,
        fallbackReason: reason,
        policyMask: this.showdownFallback.lastSource === 'mcts' ? 1 : 0,
        valueMask: 1,
        replyMask: 0,
        completedSimulations: this.showdownFallback.lastSimulations,
      };
      return chosen;
    };

    // Hypothetical branch-level qualification: reject if any legal self action
    // can introduce an unsupported mechanic (e.g. Substitute) into search branches.
    if (legalActions.some(a => a.kind === 'move' && (a.moveId ?? a.label).toLowerCase().replace(/[^a-z0-9]/g, '') === 'substitute')) {
      return await fallbackToShowdown('branch-unqualified:substitute-move');
    }

    const ownActiveSp = (observation.self.active[0]?.species ?? '').toLowerCase();
    const oppActiveSp = (observation.opponent.active[0]?.species ?? '').toLowerCase();
    if (ownActiveSp.includes('zoroark') || oppActiveSp.includes('zoroark')) {
      return await fallbackToShowdown('illusion-species');
    }

    const sampled = sampleOpponentTeams(observation, this.rng, this.worlds, SIMULATOR_SEARCH_PRIOR);
    if (!sampled.length) {
      return await fallbackToShowdown('belief-sampling-empty');
    }

    const enabledMoves = new Set(
      legalActions.filter(a => a.kind === 'move' && a.moveId).map(a => a.moveId!.toLowerCase().replace(/[^a-z0-9]/g, '')),
    );
    const disabledOwnMoves = new Set<string>();
    for (const m of observation.self.active[0]?.moves ?? []) {
      const mid = m.toLowerCase().replace(/[^a-z0-9]/g, '');
      if (mid && !enabledMoves.has(mid)) disabledOwnMoves.add(mid);
    }

    const tasks: Array<{ id: string; type: 'mcts'; seed: number; state: string; iterations: number; maxTimeMs: number }> = [];
    for (let w = 0; w < sampled.length; w++) {
      const worldSeed = deriveBattleSeed(this.rng.next(), 'hybrid-world', w);
      try {
        const battle = buildSearchPosition(observation, sampled[w]!, worldSeed);
        const stateStr = battleToPokeState(battle, {
          forceSwitchSelf: false,
          forceSwitchOpponent: false,
          disabledOwnMoves,
        });
        if (!stateStr) continue;
        tasks.push({
          id: `w${w}`,
          type: 'mcts',
          seed: (worldSeed[0]! ^ (w + 1)) >>> 0,
          state: stateStr,
          iterations: this.rustIterations,
          maxTimeMs: this.maxTimeMs,
        });
      } catch {
        // Skip unbuildable world.
      }
    }

    if (tasks.length === 0) {
      return await fallbackToShowdown('no-buildable-world');
    }

    try {
      const { results } = await runRustTasks(this.binaryPath, tasks);
      const visitTotals = new Map<string, number>(legalActions.map(a => [a.id, 0]));
      let totalIters = 0;
      const worldShare = 1 / tasks.length;

      for (const t of tasks) {
        const res = results.get(t.id);
        if (!res || res.error || !Array.isArray(res.s1Policy)) {
          return await fallbackToShowdown(String(res?.error ?? 'rust-worker-error'));
        }
        if (res.searchTargetQualified === false) {
          return await fallbackToShowdown(String(res.contaminationReason ?? 'search-unqualified'));
        }
        let unmappedProb = 0;
        for (const entry of res.s1Policy as RustActionEntry[]) {
          const match = matchRustActionToLegal(entry.action, legalActions, observation);
          const prob = Number.isFinite(entry.prob) ? entry.prob : 0;
          if (!match) {
            unmappedProb += prob;
            continue;
          }
          visitTotals.set(
            match.id,
            (visitTotals.get(match.id) ?? 0) + worldShare * prob,
          );
        }
        if (unmappedProb > 0.01) {
          return await fallbackToShowdown(`branch-unqualified:unmapped-policy-mass:${unmappedProb.toFixed(3)}`);
        }
        totalIters += Number(res.iterations ?? 0);
      }

      let best = legalActions[0]!;
      let bestProb = -1;
      for (const a of legalActions) {
        const p = visitTotals.get(a.id) ?? 0;
        if (p > bestProb) {
          bestProb = p;
          best = a;
        }
      }
      if (bestProb <= 0) {
        return await fallbackToShowdown('zero-mapped-prob');
      }

      this.rustDecisions++;
      this.lastMeta = {
        environmentEngine: 'pokemon-showdown@0.11.11',
        teacherEngine: 'rust-mcts',
        teacherVersion: '1.0.0-custom',
        searchTargetQualified: true,
        fallbackReason: null,
        policyMask: this.allowRustPolicyTargets ? 1 : 0,
        valueMask: 1,
        replyMask: 0,
        completedSimulations: totalIters,
      };
      return best;
    } catch (err) {
      return await fallbackToShowdown(err instanceof Error ? err.message : String(err));
    }
  }
}
