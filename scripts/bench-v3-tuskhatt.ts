import { readFileSync } from 'node:fs';
import { runBattle } from '../src/engine/battle.js';
import type { Policy } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile, validateTeamText } from '../src/engine/validate.js';
import { createChampionLadderPolicy } from '../src/policies/champion-mcts.js';
import { Gen5EntityPolicy, loadGen5EntityOnnx } from '../src/policies/gen5-entity.js';
import { simulatorSearch } from '../src/policies/search.js';

interface SampleTeam {
  id: string;
  name: string;
  archetype: string;
  exportText: string;
}

const GAUNTLET_IDS = [
  'smogon-606911ff32de9054', // Gliscor + Ting-Lu + Gholdengo hazard stack
  'smogon-b4e8df08fd0f2cd0', // Dondozo + Blissey + Gliscor + Clodsire stall
  'smogon-6f297b455ff4bc8d', // Garganacl + Slowking-G + Zamazenta balance
  'smogon-5c4f42f851875eb2', // Kyurem + Slowking-G + Ogerpon-W + Cinderace
  'smogon-db72851a1da24048', // Darkrai + Zamazenta + Raging Bolt + Deoxys-S HO
  'smogon-d7e975c47e07fd96', // Samu-Cress mirror
];

async function runArm(
  label: string,
  policyId: 'high-elo-v1-rust-hybrid' | 'gen5-v3-rust-hybrid',
  teamFile: string,
  gauntlet: Array<{ id: string; team: ReturnType<typeof assertLegalTeam> }>,
  v1Pred: Awaited<ReturnType<typeof loadGen5EntityOnnx>>,
) {
  const pilotTeam = assertLegalTeam(validateTeamFile(teamFile));
  const pilot = await createChampionLadderPolicy(policyId, 920100);
  let wins = 0;
  let losses = 0;
  let rejected = 0;
  const vsEach: Record<string, string> = {};
  const lats: number[] = [];

  try {
    for (let gIdx = 0; gIdx < gauntlet.length; gIdx++) {
      const g = gauntlet[gIdx]!;
      let gw = 0;
      let gl = 0;
      for (const oppKind of ['high-elo-raw', 'sim-search'] as const) {
        const base = 930000 + gIdx * 100 + (oppKind === 'sim-search' ? 50 : 0);
        for (const side of ['p1', 'p2'] as const) {
          const oppPol: Policy =
            oppKind === 'high-elo-raw'
              ? new Gen5EntityPolicy(v1Pred, base + (side === 'p1' ? 11 : 22))
              : simulatorSearch.create(base + (side === 'p1' ? 33 : 44));
          const wrapped: Policy = {
            id: pilot.id,
            version: pilot.version,
            async choose(obs, legal, opts) {
              const t0 = performance.now();
              const a = await pilot.choose(obs, legal, opts);
              lats.push(performance.now() - t0);
              return a;
            },
          };
          const res = await runBattle({
            id: `v3bench-${label}-${g.id}-${oppKind}-${side}`,
            format: 'gen9ou',
            seed: [base + 1, base + 2, base + 3, base + 4],
            p1: { name: 'P1', team: side === 'p1' ? pilotTeam : g.team, policy: side === 'p1' ? wrapped : oppPol },
            p2: { name: 'P2', team: side === 'p2' ? pilotTeam : g.team, policy: side === 'p2' ? wrapped : oppPol },
          });
          rejected += res.rejected.p1.length + res.rejected.p2.length;
          if (res.winner === side) {
            wins++;
            gw++;
          } else if (res.winner) {
            losses++;
            gl++;
          }
        }
      }
      vsEach[g.id.slice(7, 13)] = `${gw}-${gl}`;
    }
  } finally {
    await pilot.close?.();
  }
  const wr = ((100 * wins) / Math.max(1, wins + losses)).toFixed(1);
  const meanMs = lats.length ? (lats.reduce((a, b) => a + b, 0) / lats.length).toFixed(1) : '0';
  console.log(`${label.padEnd(34)} => ${wins}W-${losses}L (${wr}%) | meanMs=${meanMs} rej=${rejected} | ${JSON.stringify(vsEach)}`);
}

async function main() {
  const all = (JSON.parse(readFileSync('data/teams/smogon-samples-2026-12.json', 'utf8')) as { teams: SampleTeam[] }).teams;
  const byId = new Map(all.map(t => [t.id, t]));
  const gauntlet = GAUNTLET_IDS.map(id => {
    const t = byId.get(id)!;
    return { id, team: assertLegalTeam(validateTeamText(t.exportText, 'gen9ou', t.name)) };
  });
  const v1Pred = await loadGen5EntityOnnx('data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx', {
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
  });

  await runArm('v1-rust-hybrid + samu-cress-v3', 'high-elo-v1-rust-hybrid', 'data/teams/champion-samu-cress-v3.txt', gauntlet, v1Pred);
  await runArm('v1-rust-hybrid + tuskhatt-v4', 'high-elo-v1-rust-hybrid', 'data/teams/champion-tuskhatt-v4.txt', gauntlet, v1Pred);
  await runArm('v3-rust-hybrid + tuskhatt-v4', 'gen5-v3-rust-hybrid', 'data/teams/champion-tuskhatt-v4.txt', gauntlet, v1Pred);
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
