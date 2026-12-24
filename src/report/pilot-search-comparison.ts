import type { PilotComparisonMode } from './telemetry.js';

/** Existing static-evaluator one-turn search (sampled worlds, positional scores). */
export const STATIC_SEARCH_POLICY_ID = 'search-oneturn';
/** New one-turn search that advances both actions through the simulator. */
export const SIMULATOR_SEARCH_POLICY_ID = 'simulator-search';

export interface PilotComparisonArm {
  label: string;
  policyId: string;
  model: string | null;
}

/**
 * Arms for `--search-comparison`: the frozen heuristic incumbent, the static
 * search-oneturn arm, the simulator-search arm, and (unless local-only) the
 * standard Decider. All arms run the identical task-4 finals schedule; the
 * driver keeps the experiment id, seeds, teams and opponents unchanged.
 */
export function searchComparisonArms(options: {
  incumbentPolicyId: string;
  localOnly: boolean;
  standardModel: string;
}): PilotComparisonArm[] {
  const arms: PilotComparisonArm[] = [
    { label: 'heuristic', policyId: options.incumbentPolicyId, model: null },
    { label: STATIC_SEARCH_POLICY_ID, policyId: STATIC_SEARCH_POLICY_ID, model: null },
    { label: SIMULATOR_SEARCH_POLICY_ID, policyId: SIMULATOR_SEARCH_POLICY_ID, model: null },
  ];
  if (!options.localOnly) {
    arms.push({ label: 'standard', policyId: 'pplx-decider', model: options.standardModel });
  }
  return arms;
}

/** Reject flag combinations that would misdescribe the comparison being run. */
export function assertValidPilotComparisonFlags(options: {
  mode: PilotComparisonMode;
  localOnly: boolean;
  fakeProvider: boolean;
}): void {
  if (options.localOnly && options.mode !== 'search-comparison') {
    throw new Error('--local-only requires --search-comparison (the default comparison includes the Decider arms)');
  }
  if (options.localOnly && options.fakeProvider) {
    throw new Error('--local-only is incompatible with --fake-provider: the fake provider simulates the network Decider arm that local-only excludes');
  }
}
