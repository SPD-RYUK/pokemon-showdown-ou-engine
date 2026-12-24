import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  LADDER_ANCHOR_POLICY_ID,
  LADDER_ANCHOR_TEAM_ID,
  LADDER_RETIRED_POLICY_IDS,
  LADDER_RETIRED_TEAM_IDS,
} from '../src/live/ladder.js';
import { parseLadderArgs, runLadder } from '../scripts/ladder.js';
import { makeNeuralReplyHook } from '../src/policies/champion-mcts.js';
import { V3_ACTION_DIM, V3_ENTITY_COUNT, V3_ENTITY_DIM, V3_GLOBAL_DIM } from '../src/policies/gen5-entity-v3-features.js';
import { ENTITY_COUNT, ENTITY_DIM, GLOBAL_DIM } from '../src/policies/gen5-entity-features.js';
import { RustMctsPolicy, createRustMctsPolicy } from '../src/policies/rust-mcts.js';
import type { Gen5EntityInput } from '../src/policies/gen5-entity.js';
import type { Observation, ObservedPokemon, Policy } from '../src/engine/types.js';
import { buildWitnessScenario } from '../scripts/simulator-search-witness.js';

const dirs: string[] = [];
const policies: RustMctsPolicy[] = [];

afterEach(async () => {
  for (const p of policies.splice(0)) await p.close();
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

function mon(species: string): ObservedPokemon {
  return {
    ident: `p1a: ${species}`,
    species,
    level: 100,
    gender: '',
    hpPercent: 100,
    hpText: '100/100',
    status: '',
    fainted: false,
    active: true,
    boosts: {},
    revealedMoves: [],
    terastallized: false,
  };
}

describe('Phase 0 active ladder anchor and retired arms', () => {
  it('exports high-elo-v1-mcts-v2 on champion-samu-cress-v3 as the active anchor', () => {
    expect(LADDER_ANCHOR_POLICY_ID).toBe('high-elo-v1-mcts-v2');
    expect(LADDER_ANCHOR_TEAM_ID).toBe('champion-samu-cress-v3');
    expect(LADDER_RETIRED_POLICY_IDS).toContain('high-elo-v1-rust-hybrid');
    expect(LADDER_RETIRED_POLICY_IDS).toContain('samu-rl-v2-rust-hybrid');
    expect(LADDER_RETIRED_POLICY_IDS).toContain('high-elo-v1-rust-rerank');
    expect(LADDER_RETIRED_POLICY_IDS).toContain('gen5-v3-rust-hybrid');
    expect(LADDER_RETIRED_TEAM_IDS).toContain('champion-tuskhatt-v4');
  });

  it('refuses new live runs with retired policies or teams unless --allow-retired is passed', () => {
    expect(() =>
      parseLadderArgs([
        '--live', '--confirm-rated-ladder', '--bot-account', 'MyBot',
        '--journal', 'j.jsonl', '--policy', 'samu-rl-v2-rust-hybrid',
      ]),
    ).toThrow(/retired/i);

    expect(() =>
      parseLadderArgs([
        '--live', '--confirm-rated-ladder', '--bot-account', 'MyBot',
        '--journal', 'j.jsonl', '--team', 'champion-tuskhatt-v4',
      ]),
    ).toThrow(/retired/i);

    // Explicit opt-in still parses for diagnostics/reproduction.
    const opts = parseLadderArgs([
      '--live', '--confirm-rated-ladder', '--bot-account', 'MyBot',
      '--journal', 'j.jsonl', '--policy', 'samu-rl-v2-rust-hybrid', '--allow-retired',
    ]);
    expect(opts.policyId).toBe('samu-rl-v2-rust-hybrid');
    expect(opts.allowRetired).toBe(true);

    // Resuming an existing historical journal is allowed without --allow-retired.
    const resumeOpts = parseLadderArgs([
      '--live', '--confirm-rated-ladder', '--bot-account', 'MyBot',
      '--resume', 'old.jsonl', '--policy', 'high-elo-v1-rust-hybrid',
    ]);
    expect(resumeOpts.resume).toBe('old.jsonl');
  });

  it('rejects unqualified Rust MCTS responses (searchTargetQualified false or missing)', async () => {
    const { observation, actions } = buildWitnessScenario();
    const policy = createRustMctsPolicy(7, { worlds: 2, iterations: 64 });
    policies.push(policy);

    const mockRunBatch = vi.fn(async (tasks: Array<Record<string, unknown>>) => {
      const map = new Map<string, Record<string, unknown>>();
      // World 0: explicitly false; World 1: missing field
      map.set(String(tasks[0]!.id), {
        searchTargetQualified: false,
        contaminationReason: 'unsupported-move',
        iterations: 32,
        computeMs: 5,
        s1Policy: [{ action: { kind: 'move', moveId: actions[0]!.moveId }, prob: 1, q: 0.9 }],
      });
      if (tasks[1]) {
        map.set(String(tasks[1].id), {
          iterations: 32,
          computeMs: 5,
          s1Policy: [{ action: { kind: 'move', moveId: actions[0]!.moveId }, prob: 1, q: 0.9 }],
        });
      }
      return map;
    });

    (policy as unknown as { client: { runBatch: typeof mockRunBatch; close: () => Promise<void> } }).client = {
      runBatch: mockRunBatch,
      close: async () => {},
    };

    const chosen = await policy.choose(observation, actions);
    expect(actions.some(a => a.id === chosen.id)).toBe(true);
    expect(policy.lastSource).toBe('fallback');
    expect(policy.lastRustWorlds).toBe(0);
    expect(policy.lastUnqualifiedWorlds).toBeGreaterThanOrEqual(1);
  });

  it('accepts Rust MCTS responses only when searchTargetQualified === true', async () => {
    const { observation, actions } = buildWitnessScenario();
    const moveAction = actions.find(a => a.kind === 'move' && a.moveId)!;
    const policy = createRustMctsPolicy(7, { worlds: 2, iterations: 64 });
    policies.push(policy);

    const mockRunBatch = vi.fn(async (tasks: Array<Record<string, unknown>>) => {
      const map = new Map<string, Record<string, unknown>>();
      map.set(String(tasks[0]!.id), {
        searchTargetQualified: true,
        contaminationReason: null,
        iterations: 40,
        computeMs: 6,
        s1Policy: [{ action: { kind: 'move', moveId: moveAction.moveId }, prob: 1, q: 0.8 }],
      });
      if (tasks[1]) {
        map.set(String(tasks[1].id), {
          searchTargetQualified: false,
          contaminationReason: 'hypothetical-branch-unsupported',
          iterations: 40,
          computeMs: 6,
          s1Policy: [{ action: { kind: 'move', moveId: actions[0]!.moveId }, prob: 1, q: 0.9 }],
        });
      }
      return map;
    });

    (policy as unknown as { client: { runBatch: typeof mockRunBatch; close: () => Promise<void> } }).client = {
      runBatch: mockRunBatch,
      close: async () => {},
    };

    const chosen = await policy.choose(observation, actions);
    expect(chosen.id).toBe(moveAction.id);
    expect(policy.lastSource).toBe('rust-mcts');
    expect(policy.lastRustWorlds).toBe(1);
    expect(policy.lastUnqualifiedWorlds).toBe(1);
  });

  it('dispatches schemaV3 dimensions in makeNeuralReplyHook when schemaV3 is true', async () => {
    const seen: Gen5EntityInput[] = [];
    const predictor = (input: Gen5EntityInput) => {
      seen.push(input);
      return { policy: [1], value: 0.5, reply: [0.2, 0.7, 0.1] as [number, number, number] };
    };
    const obs: Observation = {
      battleId: 'schema-v3-hook',
      turn: 1,
      player: 'p1',
      format: 'gen9ou',
      requestType: 'move',
      self: { active: [mon('Great Tusk')], bench: [], roster: [mon('Great Tusk')] },
      opponent: { active: [mon('Gholdengo')], revealed: [mon('Gholdengo')] },
      field: { weather: '', terrain: '', sides: { p1: [], p2: [] } },
      history: [],
    };
    const hookV1 = makeNeuralReplyHook(predictor, false);
    const hookV3 = makeNeuralReplyHook(predictor, true);
    await hookV1.predict(obs);
    await hookV3.predict(obs);

    expect(seen[0]!.entities.length).toBe(ENTITY_COUNT * ENTITY_DIM);
    expect(seen[0]!.global.length).toBe(GLOBAL_DIM);
    expect(seen[1]!.entities.length).toBe(V3_ENTITY_COUNT * V3_ENTITY_DIM);
    expect(seen[1]!.global.length).toBe(V3_GLOBAL_DIM);
    expect(seen[1]!.actions.length).toBe(V3_ACTION_DIM);
  });

  it('writes opt-in sanitized decision traces and opponent rating metadata when traceDir is enabled', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'ladder-trace-'));
    dirs.push(dir);
    const journal = join(dir, 'j.jsonl');
    const traceDir = join(dir, 'traces');
    const PASSWORD = 'secret-password-trace-test';
    const sent: string[] = [];
    let handlers: { message?: (data: string) => void; close?: () => void } = {};
    const transportFactory = vi.fn((_url: string, h: typeof handlers) => {
      handlers = h;
      return { send: (data: string) => sent.push(data), close: () => handlers.close?.() };
    });
    const fetchFn = vi.fn(async () => ({
      ok: true,
      status: 200,
      text: async () => `]{"assertion":"abc,mybot,10,1,localhost;sig123"}`,
    }));
    const createPrimaryPolicy = vi.fn(async () => {
      const p: Policy & { close(): Promise<void> } = {
        id: 'high-elo-v1-mcts-v2',
        version: 'trace-test',
        choose: (_o, legals) => legals[0]!,
        close: async () => {},
      };
      return p;
    });
    const args = [
      '--live', '--confirm-rated-ladder', '--bot-account', 'MyBot',
      '--policy', 'high-elo-v1-mcts-v2', '--team', 'champion-samu-cress-v3',
      '--journal', journal, '--trace-dir', traceDir, '--settle-ms', '20',
    ];
    const run = runLadder(parseLadderArgs(args), {
      SHOWDOWN_PUBLIC_USERNAME: 'MyBot',
      SHOWDOWN_PUBLIC_PASSWORD: PASSWORD,
    }, { transportFactory: transportFactory as never, fetchFn: fetchFn as never, createPrimaryPolicy });

    const tick = async () => {
      for (let i = 0; i < 6; i++) await new Promise(r => setTimeout(r, 2));
    };
    await tick();
    handlers.message?.('|challstr|4|abc');
    await tick();
    handlers.message?.('|updateuser| MyBot|1|1|{}\n|updatesearch|{"searching":[],"games":null}');
    await tick();
    handlers.message?.('|updatesearch|{"searching":["gen9ou"],"games":null}');
    const room = 'battle-gen9ou-3000000001';
    handlers.message?.([
      `>${room}`,
      '|init|battle',
      '|player|p1|MyBot|1|1413',
      '|player|p2|OppPlayer|2|1440',
      '|tier|[Gen 9] OU',
      '|rated|',
      '|poke|p1|Great Tusk|',
      '|poke|p2|Dragapult|',
      '|start|',
      '|switch|p1a: TuskNick|Great Tusk|100/100',
      '|switch|p2a: PultNick|Dragapult|100/100',
      '|turn|1',
      '|c|OppPlayer|secret-chat-line',
      '|request|{"active":[{"moves":[{"move":"Headlong Rush","id":"headlongrush","pp":8,"maxpp":8,"target":"normal","disabled":false}]}],"side":{"name":"MyBot","id":"p1","pokemon":[{"ident":"p1: Great Tusk","details":"Great Tusk","condition":"371/371","active":true,"stats":{"atk":361,"def":298,"spa":127,"spd":142,"spe":299},"moves":["headlongrush"],"baseAbility":"protosynthesis","item":"heavyboots","teraType":"Ghost"}]},"rqid":2}',
      '|-terastallize|p2a: PultNick|Dragon',
      '|win|OppPlayer',
      "|raw|MyBot's rating: 1413 &rarr; <strong>1398</strong> (-15 for losing)",
      "|raw|OppPlayer's rating: 1440 &rarr; <strong>1455</strong> (+15 for winning)",
    ].join('\n'));
    await tick();

    const summary = await run;
    expect(summary.state).toBe('done');

    const journalRecords = readFileSync(journal, 'utf8').trim().split('\n').map(l => JSON.parse(l) as Record<string, unknown>);
    const result = journalRecords.find(r => r.type === 'result')!;
    expect(result.oppRatingBefore).toBe(1440);
    expect(result.oppRatingAfter).toBe(1455);
    expect(result.leadSpecies).toEqual({ p1: 'Great Tusk', p2: 'Dragapult' });
    expect(result.firstTeraTurn).toEqual({ p1: null, p2: 1 });

    const traceFile = join(traceDir, `${room}.jsonl`);
    expect(existsSync(traceFile)).toBe(true);
    const traceText = readFileSync(traceFile, 'utf8');
    expect(traceText).not.toContain(PASSWORD);
    expect(traceText).not.toContain('secret-chat-line');
    expect(traceText).not.toContain('sig123');
    const traceRec = JSON.parse(traceText.trim().split('\n')[0]!) as Record<string, unknown>;
    expect(traceRec.turn).toBe(1);
    expect(Array.isArray(traceRec.legalActions)).toBe(true);
    expect(Array.isArray(traceRec.visiblePrefix)).toBe(true);
    expect(traceRec.chosenId).toBeDefined();
    expect(traceRec.request).toBeDefined();
  });
});
