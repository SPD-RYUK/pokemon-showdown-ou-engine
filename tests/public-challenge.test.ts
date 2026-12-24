import { describe, expect, it, vi } from 'vitest';
import Showdown from 'pokemon-showdown';
import { validateTeamFile } from '../src/engine/validate.js';
import type { LegalAction, Policy } from '../src/engine/types.js';
import {
  PublicChallengeController,
  buildChallengePlan,
  validatePublicChallengeConfig,
  type PublicChallengeConfig,
} from '../src/live/public-challenge.js';
import { createWorkerPolicy } from '../src/live/worker-policy.js';

const validation = validateTeamFile('data/teams/curated/balance.txt');
const team = validation.team;
const packedTeam = validation.packed;
const tick = async (ms = 0) => {
  await new Promise(resolve => setTimeout(resolve, ms));
  await new Promise(resolve => setTimeout(resolve, 0));
};

const firstLegalPolicy: Policy = {
  id: 'mock-first-legal',
  version: 'test',
  choose: (_obs, actions: LegalAction[]) => actions[0]!,
};

function baseConfig(overrides: Partial<PublicChallengeConfig> = {}): PublicChallengeConfig {
  return {
    username: 'MyBot',
    opponent: 'Alice',
    allowlist: ['Alice'],
    team,
    packedTeam,
    teamId: 'balance',
    policyId: 'simulator-search',
    format: 'gen9ou',
    seed: 7,
    deadlineMs: 1000,
    ...overrides,
  };
}

function setup(overrides: Partial<PublicChallengeConfig> = {}) {
  const sent: Array<{ room: string; text: string }> = [];
  const createPolicy = vi.fn((_id: string, _seed: number) => firstLegalPolicy);
  const controller = new PublicChallengeController(baseConfig(overrides), {
    send: (room, text) => sent.push({ room, text }),
    createPolicy: createPolicy as never,
  });
  return { controller, sent, createPolicy };
}

const moveRequest = {
  rqid: 1,
  active: [{
    moves: [
      { move: 'Tackle', id: 'tackle', pp: 10, maxpp: 10, target: 'normal' },
      { move: 'Splash', id: 'splash', pp: 10, maxpp: 10, target: 'self' },
    ],
    canTerastallize: false,
  }],
  side: {
    id: 'p1',
    name: 'MyBot',
    pokemon: [
      { ident: 'p1: Great Tusk', details: 'Great Tusk', condition: '371/371', active: true, stats: { atk: 361, def: 298, spa: 127, spd: 143, spe: 300 }, moves: ['tackle', 'splash'] },
      { ident: 'p1: Kingambit', details: 'Kingambit', condition: '341/341', active: false, stats: { atk: 405, def: 277, spa: 140, spd: 206, spe: 199 }, moves: ['kowtowcleave'] },
    ],
  },
};

describe('config validation (fail closed before any traffic)', () => {
  it('accepts the simulator-search balance gen9ou single-allowlist config and defaults to dry-run', () => {
    const normalized = validatePublicChallengeConfig(baseConfig());
    expect(normalized.dryRun).toBe(true);
    expect(normalized.enabled).toBe(false);
    expect(normalized.opponentUserid).toBe('alice');
    expect(normalized.format).toBe('gen9ou');
    expect(normalized.policyId).toBe('simulator-search');
    expect(normalized.teamId).toBe('balance');
  });

  it.each([
    ['opponent not allowlisted', { opponent: 'Mallory', allowlist: ['Alice'] }],
    ['empty allowlist', { allowlist: [] }],
    ['allowlist with extra user', { allowlist: ['Alice', 'Mallory'] }],
    ['opponent is self', { opponent: 'mybot', allowlist: ['mybot'] }],
    ['rated format', { format: 'gen9ratedou' }],
    ['ladder format', { format: 'gen9ou-rated' }],
    ['random format', { format: 'gen9randombattle' }],
    ['wrong policy', { policyId: 'positional-heuristic' }],
    ['wrong team', { teamId: 'offense' }],
    ['opponent with comma framing', { opponent: 'Alice, gen9ou', allowlist: ['Alice, gen9ou'] }],
    ['opponent with pipe framing', { opponent: 'Alice|/search', allowlist: ['Alice|/search'] }],
    ['empty packed team', { packedTeam: '' }],
  ])('rejects %s', (_label, overrides) => {
    expect(() => validatePublicChallengeConfig(baseConfig(overrides as Partial<PublicChallengeConfig>))).toThrow();
  });

  it('rejects a packed team that does not match the validated team', () => {
    expect(() => validatePublicChallengeConfig(baseConfig({ packedTeam: 'Gliscor||' }))).toThrow(/match/i);
  });

  it('derives packed team from the team when packedTeam is omitted', () => {
    const { packedTeam: _omit, ...rest } = baseConfig();
    const normalized = validatePublicChallengeConfig(rest);
    expect(normalized.packedTeam).toBe(Showdown.Teams.pack(team));
    expect(normalized.packedTeam).toBe(packedTeam);
  });
});

describe('dry-run default (no traffic)', () => {
  it('plans utm + one gen9ou challenge and sends nothing by default', () => {
    const { controller, sent } = setup();
    const outcome = controller.start();
    expect(outcome).toEqual(expect.objectContaining({ sent: false, dryRun: true }));
    expect(sent).toEqual([]);
    expect(controller.state).toBe('planned');
    expect(controller.challengeCount).toBe(0);
    const plan = controller.plan();
    expect(plan).toEqual([
      { room: '', text: `|/utm ${packedTeam}` },
      { room: '', text: '|/challenge Alice, gen9ou' },
    ]);
    expect(buildChallengePlan(baseConfig())).toEqual(plan);
  });

  it('refuses live mode without explicit enabled=true and still sends nothing', () => {
    const { controller, sent } = setup({ dryRun: false });
    expect(() => controller.start()).toThrow(/enabled/i);
    expect(sent).toEqual([]);
    expect(controller.challengeCount).toBe(0);
  });
});

describe('live single friendly challenge', () => {
  it('sends exactly /utm then one /challenge ... , gen9ou, and never a second challenge', () => {
    const { controller, sent } = setup({ dryRun: false, enabled: true });
    const outcome = controller.start();
    expect(outcome.sent).toBe(true);
    expect(controller.state).toBe('challenged');
    expect(controller.challengeCount).toBe(1);
    expect(sent).toEqual([
      { room: '', text: `|/utm ${packedTeam}` },
      { room: '', text: '|/challenge Alice, gen9ou' },
    ]);
    const all = sent.map(s => s.text).join('\n');
    expect(all).not.toMatch(/\/search|\/ladder|rated/i);
    expect(() => controller.start()).toThrow(/single|already/i);
    expect(sent).toHaveLength(2);
    expect(controller.challengeCount).toBe(1);
  });

  it('uses simulator-search as the primary policy and a fast positional fallback in battle', async () => {
    const { controller, sent, createPolicy } = setup({ dryRun: false, enabled: true });
    controller.start();
    controller.handleLine('', '|updatechallenges|{"challengeTo":{"to":"alice","format":"gen9ou"},"challengesFrom":{},"challenges":{}}');
    expect(controller.state).toBe('challenged');
    controller.handleLine('battle-gen9ou-42', '|init|battle');
    expect(controller.state).toBe('battling');
    expect(controller.roomId).toBe('battle-gen9ou-42');
    expect(createPolicy).toHaveBeenCalledWith('simulator-search', 7);
    expect(createPolicy).toHaveBeenCalledWith('positional-heuristic', expect.any(Number));

    controller.handleLine('battle-gen9ou-42', `|request|${JSON.stringify(moveRequest)}`);
    await tick(30);
    const chooses = sent.filter(s => s.text.includes('/choose'));
    expect(chooses).toHaveLength(1);
    expect(chooses[0]!.text).toContain('/choose move 1|1');

    controller.handleLine('battle-gen9ou-42', '|win|MyBot');
    expect(controller.state).toBe('ended');
    expect(controller.result).toContain('MyBot');
    // No further traffic or challenges after the battle ends.
    const before = sent.length;
    controller.handleLine('battle-gen9ou-42', `|request|${JSON.stringify({ ...moveRequest, rqid: 2 })}`);
    controller.handleLine('', '|updatechallenges|{"challengeTo":null,"challengesFrom":{}}');
    await tick(30);
    expect(sent.length).toBe(before);
    expect(controller.challengeCount).toBe(1);
  });

  it('creates the battle bot with the balance team and gen9ou format', async () => {
    const botOptions: unknown[] = [];
    const sent: Array<{ room: string; text: string }> = [];
    const controller = new PublicChallengeController(baseConfig({ dryRun: false, enabled: true }), {
      send: (room, text) => sent.push({ room, text }),
      createPolicy: (id: string) => ({ ...firstLegalPolicy, id }),
      battleBotFactory: ((_room: string, _send: unknown, botTeam: unknown, _policy: unknown, opts: unknown) => {
        botOptions.push({ botTeam, opts });
        return { onLine: () => {} };
      }) as never,
    });
    controller.start();
    controller.handleLine('battle-gen9ou-9', '|init|battle');
    expect(botOptions).toHaveLength(1);
    const captured = botOptions[0] as { botTeam: unknown; opts: { format: string; deadlineMs: number; sendTeam: boolean; fallback: Policy } };
    expect(captured.botTeam).toBe(team);
    expect(captured.opts.format).toBe('gen9ou');
    expect(captured.opts.sendTeam).toBe(false);
    expect(captured.opts.deadlineMs).toBe(1000);
    expect(captured.opts.fallback.id).toBe('positional-heuristic');
  });

  it('fails closed (no resend, no accept) on an unexpected challenge target or format', () => {
    const { controller, sent } = setup({ dryRun: false, enabled: true });
    controller.start();
    controller.handleLine('', '|updatechallenges|{"challengeTo":{"to":"mallory","format":"gen9ou"},"challengesFrom":{}}');
    expect(controller.state).toBe('failed');
    expect(sent).toHaveLength(2);
    expect(sent.map(s => s.text).join('\n')).not.toContain('/accept');
    expect(sent.map(s => s.text).join('\n')).not.toContain('/challenge Mallory');
  });

  it('never accepts an inbound challenge, even from the allowlisted user', () => {
    const { controller, sent } = setup({ dryRun: false, enabled: true });
    controller.start();
    controller.handleLine('', '|updatechallenges|{"challengeTo":null,"challengesFrom":{"alice":"gen9ou"}}');
    expect(sent.map(s => s.text).join('\n')).not.toContain('/accept');
    expect(controller.state).toBe('challenged');
  });

  it('fails without retry on a global popup during challenge and can cancel exactly once', () => {
    const { controller, sent } = setup({ dryRun: false, enabled: true });
    controller.start();
    expect(controller.cancel()).toBe(true);
    expect(sent.at(-1)).toEqual({ room: '', text: '|/cancelchallenge Alice' });
    expect(controller.state).toBe('cancelled');
    expect(controller.cancel()).toBe(false);
    expect(sent.filter(s => s.text.includes('cancelchallenge'))).toHaveLength(1);

    const second = setup({ dryRun: false, enabled: true });
    second.controller.start();
    second.controller.handleLine('', '|popup|The challenge was rejected.');
    expect(second.controller.state).toBe('failed');
    expect(second.sent).toHaveLength(2);
  });

  it('ignores battle traffic before live start and after dry-run planning', async () => {
    const { controller, sent } = setup(); // dry-run default
    controller.start();
    controller.handleLine('battle-gen9ou-1', `|request|${JSON.stringify(moveRequest)}`);
    await tick(20);
    expect(sent).toEqual([]);
    expect(controller.state).toBe('planned');
  });
});

describe('persistent worker primary (9A.1 follow-up)', () => {
  it('uses an injected pre-created primary instead of createPolicy for simulator-search', async () => {
    const sent: Array<{ room: string; text: string }> = [];
    const primaryClose = vi.fn(async () => {});
    let primaryChooses = 0;
    const primary: Policy & { close: () => Promise<void> } = {
      id: 'simulator-search',
      version: 'worker-test',
      choose: (_obs, actions) => { primaryChooses++; return actions[0]!; },
      close: primaryClose,
    };
    const createPolicy = vi.fn((_id: string, _seed: number) => firstLegalPolicy);
    const controller = new PublicChallengeController(baseConfig({ dryRun: false, enabled: true }), {
      send: (room, text) => sent.push({ room, text }),
      createPolicy: createPolicy as never,
      primaryPolicy: primary,
      ownsPrimaryPolicy: true,
    });
    controller.start();
    controller.handleLine('battle-gen9ou-42', '|init|battle');
    expect(createPolicy).not.toHaveBeenCalledWith('simulator-search', expect.anything());
    expect(createPolicy).toHaveBeenCalledWith('positional-heuristic', expect.any(Number));
    controller.handleLine('battle-gen9ou-42', `|request|${JSON.stringify(moveRequest)}`);
    await tick(30);
    expect(primaryChooses).toBe(1);
    expect(sent.filter(s => s.text.includes('/choose'))).toHaveLength(1);
    controller.handleLine('battle-gen9ou-42', '|win|MyBot');
    expect(controller.state).toBe('ended');
    await controller.close();
    expect(controller.state).toBe('ended');
    expect(primaryClose).toHaveBeenCalledTimes(1);
    await controller.close();
    expect(primaryClose).toHaveBeenCalledTimes(1);
  });

  it('rejects an injected primary whose id is not simulator-search, with no traffic', () => {
    const sent: Array<{ room: string; text: string }> = [];
    expect(() => new PublicChallengeController(baseConfig({ dryRun: false, enabled: true }), {
      send: (room, text) => sent.push({ room, text }),
      primaryPolicy: { ...firstLegalPolicy, id: 'positional-heuristic' },
    })).toThrow(/simulator-search/);
    expect(sent).toEqual([]);
  });

  it('close() in challenged state fails closed and closes an owned primary exactly once', async () => {
    const primaryClose = vi.fn(async () => {});
    const controller = new PublicChallengeController(baseConfig({ dryRun: false, enabled: true }), {
      send: () => {},
      createPolicy: (() => firstLegalPolicy) as never,
      primaryPolicy: { id: 'simulator-search', version: 't', choose: () => firstLegalPolicy.choose as never, close: primaryClose } as never,
      ownsPrimaryPolicy: true,
    });
    controller.start();
    await controller.close();
    expect(controller.state).toBe('failed');
    expect(primaryClose).toHaveBeenCalledTimes(1);
    await controller.close();
    expect(primaryClose).toHaveBeenCalledTimes(1);
  });

  it('handleDisconnect cancels a blocked in-flight decision and sends nothing afterwards', async () => {
    const sent: Array<{ room: string; text: string }> = [];
    const blockedPrimary: Policy = {
      id: 'simulator-search',
      version: 'blocked-test',
      choose: () => new Promise<never>(() => {}),
    };
    const controller = new PublicChallengeController(baseConfig({ dryRun: false, enabled: true }), {
      send: (room, text) => sent.push({ room, text }),
      createPolicy: ((_id: string) => firstLegalPolicy) as never,
      primaryPolicy: blockedPrimary,
    });
    controller.start();
    controller.handleLine('battle-gen9ou-42', '|init|battle');
    controller.handleLine('battle-gen9ou-42', `|request|${JSON.stringify(moveRequest)}`);
    await tick(20);
    expect(controller.state).toBe('battling');
    expect(sent.filter(s => s.text.includes('/choose'))).toHaveLength(0);
    controller.handleDisconnect();
    expect(controller.state).toBe('failed');
    expect(controller.battleStats?.cancelled).toBeGreaterThanOrEqual(1);
    await tick(60);
    expect(sent.filter(s => s.text.includes('/choose'))).toHaveLength(0);
    controller.handleLine('battle-gen9ou-42', `|request|${JSON.stringify({ ...moveRequest, rqid: 2 })}`);
    await tick(30);
    expect(sent.filter(s => s.text.includes('/choose'))).toHaveLength(0);
  });

  it('blocked real worker primary: hard-deadline fallback fires while main thread stays responsive', async () => {
    const events: string[] = [];
    const sentAt: Array<{ text: string; at: number }> = [];
    const worker = await createWorkerPolicy('simulator-search', 7, { firstDecisionDelayMs: 800 });
    const controller = new PublicChallengeController(baseConfig({ dryRun: false, enabled: true, deadlineMs: 150 }), {
      send: (_room, text) => { sentAt.push({ text, at: performance.now() }); events.push(text.includes('/choose') ? 'choose' : 'other'); },
      createPolicy: ((_id: string) => firstLegalPolicy) as never,
      primaryPolicy: worker,
      ownsPrimaryPolicy: true,
    });
    try {
      controller.start();
      controller.handleLine('battle-gen9ou-42', '|init|battle');
      const t0 = performance.now();
      controller.handleLine('battle-gen9ou-42', `|request|${JSON.stringify(moveRequest)}`);
      void tick(25).then(() => events.push('timer'));
      let chooseAt = -1;
      for (let i = 0; i < 200 && chooseAt < 0; i++) {
        await tick(10);
        const found = sentAt.find(s => s.text.includes('/choose'));
        if (found) chooseAt = found.at;
      }
      expect(chooseAt).toBeGreaterThan(0);
      // Fallback must land on the 150ms deadline budget, long before the
      // 800ms worker block ends, and the 25ms timer must have run first.
      expect(chooseAt - t0).toBeLessThan(600);
      expect(events.indexOf('timer')).toBeGreaterThanOrEqual(0);
      expect(events.indexOf('timer')).toBeLessThan(events.indexOf('choose'));
      expect(controller.battleStats?.missedDeadline).toBeGreaterThanOrEqual(1);
      expect(controller.battleStats?.fallbacks).toBeGreaterThanOrEqual(1);
      expect(controller.battleStats?.decisions).toBeGreaterThanOrEqual(1);
      expect(sentAt.find(s => s.text.includes('/choose'))!.text).toContain('/choose');
    } finally {
      await controller.close();
    }
    expect(controller.state).toBe('failed');
    await expect(worker.choose({} as never, [] as never)).rejects.toThrow(/closed/i);
    await controller.close();
  }, 20000);
});
