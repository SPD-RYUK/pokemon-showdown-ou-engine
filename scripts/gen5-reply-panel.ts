import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { assertLegalTeam, validateTeamFile } from '../src/engine/validate.js';
import { createMcts } from '../src/policies/mcts.js';
import { Defence } from '../src/policies/defence.js';
import { loadReplyNet } from '../src/policies/gen5-reply.js';
import { simulatorSearch } from '../src/policies/search.js';
import { runPanel, roster, transferRoster, type PanelScope } from './gen5-panel.js';

export const rainArms = ['raw', 'reply', 'switch', 'setup', 'tera'] as const;
export const replyArms = ['raw', 'reply', 'counterplay'] as const;
export const transferArms = ['raw', 'reply', 'switch', 'setup', 'tera', 'counterplay', 'incumbent'] as const;
type Bound = { upper: number; n: number };
type Development = {
  sha256: string;
  checkpoint: string;
  parity: number;
  dev: { games: number; rows: number };
  excluded: number;
  network: { vsFrozen: Bound; heads: { name: string; vsFrequency: Bound }[] };
};
export function qualify(r: Development, sha: string, source: string) {
  const wins = (b: Bound) => b?.n === 6235 && Number.isFinite(b.upper) && b.upper < 0;
  return (
    r.checkpoint === sha &&
    r.sha256 === source &&
    r.parity >= 0 &&
    r.parity <= 1e-5 &&
    r.dev.games === 6235 &&
    r.dev.rows === 274018 &&
    r.excluded === 26 &&
    wins(r.network?.vsFrozen) &&
    r.network.heads.length === 3 &&
    ['switch', 'setup', 'tera'].every(
      (name, i) => r.network.heads[i]?.name === name && wins(r.network.heads[i].vsFrequency),
    )
  );
}
const hash = (x: string | Buffer) => createHash('sha256').update(x).digest('hex');
async function main(
  bundle: string,
  out: string,
  seed: number,
  pairs: number,
  scope: PanelScope = 'all',
  pilotTeam: 'pressure' | 'balance' = 'pressure',
) {
  if (scope !== 'rain' && scope !== 'all' && scope !== 'transfer') throw Error('invalid scope');
  if (pilotTeam !== 'pressure' && pilotTeam !== 'balance') throw Error('invalid pilot team');
  const model = bundle + '/gen5reply.json',
    bytes = readFileSync(model),
    sha = hash(bytes);
  const config = JSON.parse(readFileSync(bundle + '/config.json', 'utf8'));
  const net = loadReplyNet(JSON.parse(bytes.toString()), config);
  const dev = readFileSync(bundle + '/development.json');
  if (
    config.source !== 'ffef99c0dd3b5e71708fadfe33ecf88c29192917e117212ffae448d4f73fb6fc' ||
    config.data !== hash(readFileSync(bundle + '/gen5public.npz')) ||
    !qualify(JSON.parse(dev.toString()), sha, config.source)
  )
    throw Error('reply qualification failed');
  const teams = scope === 'transfer' ? transferRoster() : roster();
  const v = validateTeamFile('data/teams/fixtures/gen5-pressure.txt');
  teams.pressure = { team: assertLegalTeam(v), sha256: hash(v.packed) };
  if (teams.pressure.team.length !== 6) throw Error('incomplete pressure team');
  const arms: readonly (
    | (typeof rainArms)[number]
    | (typeof replyArms)[number]
    | (typeof transferArms)[number]
  )[] = scope === 'transfer' ? transferArms : scope === 'rain' ? rainArms : replyArms;
  await runPanel(
    out,
    seed,
    pairs,
    teams,
    pilotTeam,
    arms,
    model,
    sha,
    (arm, s, budget) =>
      arm === 'counterplay'
        ? new Defence(s, false)
        : arm === 'incumbent'
          ? simulatorSearch.create(s)
          : createMcts(s, {
              ...budget,
              replyNet: arm === 'raw' ? undefined : arm === 'reply' ? net : { ...net, head: arm },
            }),
    { development: hash(dev), source: config.source, parity: net.maxError, scope },
  );
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  await main(
    process.argv[2],
    process.argv[3],
    Number(process.argv[4]),
    Number(process.argv[5]),
    (process.argv[6] as PanelScope | undefined) ?? 'all',
    (process.argv[7] as 'pressure' | 'balance' | undefined) ?? 'pressure',
  );
