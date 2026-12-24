import { readFileSync } from 'node:fs';
import { runBattle } from '../src/engine/battle.js';
import type { Policy } from '../src/engine/types.js';
import { assertLegalTeam, validateTeamFile, validateTeamText } from '../src/engine/validate.js';
import { loadGen5EntityOnnx, Gen5EntityPolicy } from '../src/policies/gen5-entity.js';
import { createChampionLadderPolicy } from '../src/policies/champion-mcts.js';

interface SampleTeam {
  id: string;
  name: string;
  archetype: string;
  exportText: string;
}

const CANDIDATE_IDS = [
  'smogon-d7e975c47e07fd96', // current: champion-samu-cress-v3
  'smogon-606911ff32de9054', // Ting-Lu / Gliscor / Gholdengo / Dragonite / Moltres / Ogerpon
  'smogon-6f297b455ff4bc8d', // Great Tusk / Latios / Garganacl / Samurott-Hisui / Slowking-Galar / Zamazenta
  'smogon-32a68c103e80a348', // Gliscor / Gholdengo / Moltres / Samurott-Hisui / Ogerpon / Zamazenta
  'smogon-79b81439d4495cc2', // Great Tusk / Hatterene / Gholdengo / Raging Bolt / Darkrai / Dragonite
  'smogon-5c4f42f851875eb2', // Great Tusk / Mandibuzz / Ogerpon-Wellspring / Kyurem / Slowking-Galar / Cinderace
  'smogon-7ece44c7dd3fcae9', // Ting-Lu / Gholdengo / Skarmory / Dragonite / Clefable / Iron Moth
  'smogon-b4e8df08fd0f2cd0', // Clodsire / Gliscor / Corviknight / Dondozo / Blissey / Toxapex (Stall)
];

const GAUNTLET_IDS = [
  'smogon-606911ff32de9054', // Gliscor + Ting-Lu + Gholdengo hazard stack
  'smogon-b4e8df08fd0f2cd0', // Dondozo + Blissey + Gliscor + Clodsire stall
  'smogon-6f297b455ff4bc8d', // Garganacl + Slowking-G + Zamazenta balance
  'smogon-5c4f42f851875eb2', // Kyurem + Slowking-G + Ogerpon-W + Cinderace
  'smogon-db72851a1da24048', // Darkrai + Zamazenta + Raging Bolt + Deoxys-S HO
  'smogon-d7e975c47e07fd96', // Samu-Cress mirror
];

async function main() {
  const all = (JSON.parse(readFileSync('data/teams/smogon-samples-2026-12.json', 'utf8')) as { teams: SampleTeam[] }).teams;
  const byId = new Map(all.map(t => [t.id, t]));
  const pred = await loadGen5EntityOnnx('data/models/gen5-entity-high-elo-v1/gen5-entity-high-elo-v1.onnx', {
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
  });

  const validated = new Map<string, ReturnType<typeof assertLegalTeam>>();
  for (const id of new Set([...CANDIDATE_IDS, ...GAUNTLET_IDS])) {
    const t = byId.get(id)!;
    validated.set(id, assertLegalTeam(validateTeamText(t.exportText, 'gen9ou', t.name)));
  }

  const pilotPol = await createChampionLadderPolicy('high-elo-v1-rust-hybrid', 880100);
  try {
    const summary: Array<{
      id: string;
      archetype: string;
      wins: number;
      losses: number;
      wr: string;
      vsEach: Record<string, string>;
    }> = [];

    for (const cid of CANDIDATE_IDS) {
      const cTeam = validated.get(cid)!;
      let wins = 0;
      let losses = 0;
      const vsEach: Record<string, string> = {};

      for (let gIdx = 0; gIdx < GAUNTLET_IDS.length; gIdx++) {
        const gid = GAUNTLET_IDS[gIdx]!;
        const gTeam = validated.get(gid)!;
        let gw = 0;
        let gl = 0;
        for (const pair of [0, 1]) {
          const base = 990000 + gIdx * 100 + pair * 17;
          for (const side of ['p1', 'p2'] as const) {
            const oppPol: Policy = new Gen5EntityPolicy(pred, base + (side === 'p1' ? 11 : 22));
            const res = await runBattle({
              id: `audit-${cid}-${gid}-${pair}-${side}`,
              format: 'gen9ou',
              seed: [base + 1, base + 2, base + 3, base + 4],
              p1: { name: 'P1', team: side === 'p1' ? cTeam : gTeam, policy: side === 'p1' ? pilotPol : oppPol },
              p2: { name: 'P2', team: side === 'p2' ? cTeam : gTeam, policy: side === 'p2' ? pilotPol : oppPol },
            });
            if (res.winner === side) {
              wins++;
              gw++;
            } else if (res.winner) {
              losses++;
              gl++;
            }
          }
        }
        vsEach[gid.slice(7, 13)] = `${gw}-${gl}`;
      }
      const wr = ((100 * wins) / Math.max(1, wins + losses)).toFixed(1) + '%';
      const arch = byId.get(cid)!.archetype;
      console.log(`${cid} (${arch.padEnd(13)}) => ${wins}W-${losses}L (${wr}) | ${JSON.stringify(vsEach)}`);
      summary.push({ id: cid, archetype: arch, wins, losses, wr, vsEach });
    }

    summary.sort((a, b) => b.wins - a.wins);
    console.log('\n=== RANKED BY GAUNTLET WIN RATE ===');
    for (const s of summary) {
      console.log(`  ${s.wr.padStart(6)} (${s.wins}-${s.losses})  ${s.id} [${s.archetype}]`);
    }
  } finally {
    await pilotPol.close?.();
  }
}

main().catch(e => {
  console.error(e);
  process.exit(1);
});
