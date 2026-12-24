import { describe, expect, it, vi } from 'vitest';
import {
  PUBLIC_LOGIN_URL,
  PUBLIC_WS_URL,
  assertPinnedPublicLoginUrl,
  assertPinnedPublicWsUrl,
  buildTrnLine,
  fetchPasswordAssertion,
  normalizeUserid,
  parseChallstr,
  parseLoginAssertionBody,
  redactSecrets,
  type FetchLike,
} from '../src/live/public-login.js';

const PASSWORD = 'sentinel-password-NEVER-LOG';
const CHALLSTR = '4|abc123challenge';

describe('pinned official public hosts', () => {
  it('pins only the official secure WebSocket and login endpoints', () => {
    expect(PUBLIC_WS_URL).toBe('wss://sim3.psim.us/showdown/websocket');
    expect(PUBLIC_LOGIN_URL).toBe('https://play.pokemonshowdown.com/api/login');
    expect(assertPinnedPublicWsUrl(PUBLIC_WS_URL)).toBe(PUBLIC_WS_URL);
    expect(assertPinnedPublicLoginUrl(PUBLIC_LOGIN_URL)).toBe(PUBLIC_LOGIN_URL);
  });

  it.each([
    'ws://sim3.psim.us/showdown/websocket',
    'wss://sim3.psim.us:8000/showdown/websocket',
    'wss://evil.example/showdown/websocket',
    'wss://sim3.psim.us/showdown/websocket?x=1',
    'wss://sim3.psim.us/other',
    'https://sim3.psim.us/showdown/websocket',
  ])('rejects non-pinned WebSocket URL %s', url => {
    expect(() => assertPinnedPublicWsUrl(url)).toThrow(/pinned/i);
  });

  it.each([
    'http://play.pokemonshowdown.com/api/login',
    'https://play.pokemonshowdown.com/api/login?x=1',
    'https://evil.example/api/login',
    'https://login.pokemonshowdown.com/action.php',
  ])('rejects non-pinned login URL %s', url => {
    expect(() => assertPinnedPublicLoginUrl(url)).toThrow(/pinned/i);
  });
});

describe('challstr and login response parsing', () => {
  it('parses challstr keeping pipes inside the challenge value', () => {
    expect(parseChallstr(`|challstr|${CHALLSTR}`)).toEqual({
      keyid: '4',
      challenge: 'abc123challenge',
      challstr: CHALLSTR,
    });
    expect(() => parseChallstr('|challstr|no-pipe')).toThrow(/challstr/i);
    expect(() => parseChallstr('|updateuser| x|1|0|{}')).toThrow(/challstr/i);
  });

  it('parses the ]-prefixed JSON login body without modifying the assertion', () => {
    expect(parseLoginAssertionBody(']{"assertion":"token.abc-123"}')).toBe('token.abc-123');
    expect(() => parseLoginAssertionBody(']{"error":"bad password sentinel"}')).toThrow(/login failed/i);
    try {
      parseLoginAssertionBody(']{"error":"bad password sentinel"}');
    } catch (error) {
      expect(String(error)).not.toContain('sentinel');
      expect(String(error)).not.toContain('bad password');
    }
    expect(() => parseLoginAssertionBody('not json')).toThrow(/login failed/i);
    expect(() => parseLoginAssertionBody(']{"assertion":"has space"}')).toThrow(/login failed/i);
  });

  it('normalizes userids for allowlist comparison', () => {
    expect(normalizeUserid('  Alice_Y2 ')).toBe('alicey2');
    expect(normalizeUserid('Bob!')).toBe('bob');
  });
});

describe('password assertion fetch', () => {
  it('posts name/pass/challstr once to the pinned login URL and returns the assertion', async () => {
    const calls: Array<{ url: string; init: { method: string; body: string; headers: Record<string, string> } }> = [];
    const fetchFn: FetchLike = async (url, init) => {
      calls.push({ url, init: init as never });
      return { ok: true, status: 200, text: async () => ']{"assertion":"assert123"}' };
    };
    const assertion = await fetchPasswordAssertion(
      { username: 'MyBot', password: PASSWORD, challstr: CHALLSTR },
      { fetchFn },
    );
    expect(assertion).toBe('assert123');
    expect(calls).toHaveLength(1);
    expect(calls[0]!.url).toBe(PUBLIC_LOGIN_URL);
    expect(calls[0]!.init.method).toBe('POST');
    const body = new URLSearchParams(calls[0]!.init.body);
    expect(body.get('name')).toBe('MyBot');
    expect(body.get('pass')).toBe(PASSWORD);
    expect(body.get('challstr')).toBe(CHALLSTR);
  });

  it('never retries and never leaks the password on HTTP/network failure', async () => {
    const httpFetch = vi.fn<FetchLike>(async () => ({ ok: false, status: 403, text: async () => `nope ${PASSWORD}` }));
    await expect(
      fetchPasswordAssertion({ username: 'MyBot', password: PASSWORD, challstr: CHALLSTR }, { fetchFn: httpFetch }),
    ).rejects.toThrow(/HTTP 403/);
    expect(httpFetch).toHaveBeenCalledTimes(1);

    const netFetch = vi.fn<FetchLike>(async () => {
      throw new Error(`boom ${PASSWORD}`);
    });
    let message = '';
    try {
      await fetchPasswordAssertion({ username: 'MyBot', password: PASSWORD, challstr: CHALLSTR }, { fetchFn: netFetch });
    } catch (error) {
      message = String(error);
    }
    expect(message).not.toContain(PASSWORD);
    expect(netFetch).toHaveBeenCalledTimes(1);
  });

  it('rejects missing credentials and non-pinned injected login URLs without calling fetch', async () => {
    const fetchFn = vi.fn<FetchLike>();
    await expect(fetchPasswordAssertion({ username: 'MyBot', password: '', challstr: CHALLSTR }, { fetchFn })).rejects.toThrow(/password/i);
    await expect(
      fetchPasswordAssertion(
        { username: 'MyBot', password: PASSWORD, challstr: CHALLSTR },
        { fetchFn, loginUrl: 'https://evil.example/api/login' },
      ),
    ).rejects.toThrow(/pinned/i);
    expect(fetchFn).not.toHaveBeenCalled();
  });

  it('builds the /trn line and refuses secrets with framing characters', () => {
    expect(buildTrnLine('MyBot', 'assert123')).toBe('|/trn MyBot,0,assert123');
    // Real assertions are tokenData;signature with comma-joined tokenData.
    expect(buildTrnLine('MyBot', 'chal,mybot,1,1700000000,sim3.psim.us;sig')).toBe(
      '|/trn MyBot,0,chal,mybot,1,1700000000,sim3.psim.us;sig',
    );
    expect(() => buildTrnLine('MyBot', 'bad|assertion')).toThrow(/assertion/i);
    expect(() => buildTrnLine('MyBot', 'bad assertion')).toThrow(/assertion/i);
    expect(() => buildTrnLine('bad,name', 'assert123')).toThrow(/username/i);
  });
});

describe('redaction', () => {
  it('redacts raw and URL-encoded secrets and ignores empty secrets', () => {
    const secret = 'p@ss word|1';
    const line = `a=${secret} b=${encodeURIComponent(secret)} c=ok`;
    expect(redactSecrets(line, [secret, ''])).toBe('a=[REDACTED] b=[REDACTED] c=ok');
    expect(redactSecrets('clean', [secret])).toBe('clean');
  });

  it('redacts the URLSearchParams form used in the login POST body (space as +)', () => {
    const secret = 'p@ss word|1';
    const formBody = new URLSearchParams([['pass', secret]]).toString();
    const form = formBody.slice('pass='.length);
    expect(form).toBe('p%40ss+word%7C1');
    expect(redactSecrets(`leak=${form} end`, [secret])).toBe('leak=[REDACTED] end');
    expect(redactSecrets(formBody, [secret])).not.toContain(form);
  });

  it('posts exactly name/pass/challstr, no cookies, no redirect following, framing-safe encoding', async () => {
    const calls: Array<{ url: string; init: Record<string, unknown> }> = [];
    const trickyPassword = 'p@ss word|1\n&x=1';
    const fetchFn: FetchLike = async (url, init) => {
      calls.push({ url, init: init as never });
      return { ok: true, status: 200, text: async () => ']{"assertion":"assert123"}' };
    };
    await fetchPasswordAssertion(
      { username: 'MyBot', password: trickyPassword, challstr: CHALLSTR },
      { fetchFn },
    );
    expect(calls).toHaveLength(1);
    const { init } = calls[0]!;
    expect(Object.keys(init).sort()).toEqual(['body', 'credentials', 'headers', 'method', 'redirect']);
    expect(init.method).toBe('POST');
    expect(init.headers).toEqual({ 'content-type': 'application/x-www-form-urlencoded' });
    expect(init.redirect).toBe('error');
    expect(init.credentials).toBe('omit');
    const body = String(init.body);
    expect(body).not.toContain('\n');
    expect(body).not.toContain('|');
    const params = new URLSearchParams(body);
    expect([...params.keys()].sort()).toEqual(['challstr', 'name', 'pass']);
    expect(params.get('name')).toBe('MyBot');
    expect(params.get('pass')).toBe(trickyPassword);
    expect(params.get('challstr')).toBe(CHALLSTR);
    expect(calls[0]!.url).toBe(PUBLIC_LOGIN_URL);
  });
});
