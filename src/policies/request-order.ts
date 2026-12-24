import type { Observation, Policy } from '../engine/types.js';

// Only use at an offline outer request boundary, never inside a simulated branch.
export function requestOrder(obs: Observation): Observation {
  const roster = [...obs.self.roster].sort((a, b) => a.requestSlot! - b.requestSlot!);
  if (!roster.length || roster.some((m, i) => m.requestSlot !== i + 1))
    throw Error('missing or repeated request slot');
  return { ...obs, self: { ...obs.self, roster } };
}

export function withRequestOrder(inner: Policy): Policy {
  return {
    id: inner.id + '-request-order',
    version: inner.version + '+slots.1',
    choose(obs, actions, options) {
      const ordered = requestOrder(obs);
      for (const a of actions) {
        if ((a.kind === 'team' || a.kind === 'switch') && !ordered.self.roster[(a.targetIndex ?? 0) - 1])
          throw Error('out of range legal request slot');
      }
      return inner.choose(ordered, actions, options);
    },
  };
}
