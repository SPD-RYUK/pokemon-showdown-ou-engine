/**
 * Isolated public Showdown password login (9A.1).
 *
 * Pinned official secure endpoints only, one login attempt, no retries.
 * Passwords and assertions are never included in thrown messages or logs
 * produced by this module. Session cookies from the login response are
 * deliberately ignored: this slice authenticates per connection.
 */

export const PUBLIC_WS_URL = 'wss://sim3.psim.us/showdown/websocket';
export const PUBLIC_LOGIN_URL = 'https://play.pokemonshowdown.com/api/login';

export interface FetchResponseLike {
  ok: boolean;
  status: number;
  text(): Promise<string>;
}

export type FetchLike = (
  url: string,
  init: {
    method: string;
    headers: Record<string, string>;
    body: string;
    redirect: string;
    credentials: string;
  },
) => Promise<FetchResponseLike>;

export interface PasswordLoginRequest {
  username: string;
  password: string;
  challstr: string;
}

export type AssertionFetcher = (request: PasswordLoginRequest) => Promise<string>;

export function normalizeUserid(name: string): string {
  return name.trim().toLowerCase().replace(/[^a-z0-9]/g, '');
}

/** Returns the trimmed username; error messages never echo credentials. */
export function assertValidUsername(username: string): string {
  const trimmed = username.trim();
  if (
    trimmed.length < 1 ||
    trimmed.length > 30 ||
    /[\s|,]/.test(trimmed) ||
    normalizeUserid(trimmed) !== trimmed.toLowerCase().replace(/[^a-z0-9]/g, '') ||
    normalizeUserid(trimmed).length === 0
  ) {
    throw new Error('Invalid Showdown username');
  }
  return trimmed;
}

export function assertPinnedPublicWsUrl(url: string): string {
  if (url !== PUBLIC_WS_URL) {
    throw new Error(`Public Showdown WebSocket URL must be pinned to ${PUBLIC_WS_URL}`);
  }
  return url;
}

export function assertPinnedPublicLoginUrl(url: string): string {
  if (url !== PUBLIC_LOGIN_URL) {
    throw new Error(`Public Showdown login URL must be pinned to ${PUBLIC_LOGIN_URL}`);
  }
  return url;
}

/** `|challstr|KEYID|CHALLENGE` — the challenge itself may contain `|`. */
export function parseChallstr(line: string): { keyid: string; challenge: string; challstr: string } {
  const prefix = '|challstr|';
  if (!line.startsWith(prefix)) throw new Error('Expected a |challstr| message');
  const challstr = line.slice(prefix.length).trim();
  const sep = challstr.indexOf('|');
  if (sep <= 0 || sep === challstr.length - 1) throw new Error('Malformed |challstr| message');
  return { keyid: challstr.slice(0, sep), challenge: challstr.slice(sep + 1), challstr };
}

export function parseLoginAssertionBody(body: string): string {
  try {
    const json = body.startsWith(']') ? body.slice(1) : body;
    const data = JSON.parse(json) as { assertion?: unknown };
    const assertion = data.assertion;
    if (typeof assertion !== 'string' || assertion.length === 0 || /[\s|]/.test(assertion)) {
      throw new Error('missing assertion');
    }
    return assertion;
  } catch {
    // Never echo the server body: it may carry server-side error detail.
    throw new Error('Public Showdown login failed');
  }
}

export function redactSecrets(text: string, secrets: readonly string[]): string {
  let out = text;
  for (const secret of secrets) {
    if (!secret) continue;
    out = out.split(secret).join('[REDACTED]');
    const encoded = encodeURIComponent(secret);
    if (encoded !== secret) out = out.split(encoded).join('[REDACTED]');
    // The login POST body is URLSearchParams-encoded (space as '+'), which
    // differs from encodeURIComponent; redact that exact form too.
    const formEncoded = new URLSearchParams([['k', secret]]).toString().slice(2);
    if (formEncoded !== secret) out = out.split(formEncoded).join('[REDACTED]');
  }
  return out;
}

/**
 * One password-login attempt against the pinned login endpoint.
 * No redirects are followed and there is no retry: callers fail closed.
 */
export async function fetchPasswordAssertion(
  request: PasswordLoginRequest,
  options: { fetchFn?: FetchLike; loginUrl?: string } = {},
): Promise<string> {
  const loginUrl = assertPinnedPublicLoginUrl(options.loginUrl ?? PUBLIC_LOGIN_URL);
  const username = assertValidUsername(request.username);
  if (!request.password) throw new Error('Public Showdown password is required');
  const sep = request.challstr.indexOf('|');
  if (sep <= 0 || sep === request.challstr.length - 1 || /[\r\n]/.test(request.challstr)) {
    throw new Error('Malformed challstr for public Showdown login');
  }
  const fetchFn = options.fetchFn ?? ((globalThis.fetch.bind(globalThis) as unknown) as FetchLike);
  const body = new URLSearchParams({
    name: username,
    pass: request.password,
    challstr: request.challstr,
  }).toString();
  let response: FetchResponseLike;
  try {
    response = await fetchFn(loginUrl, {
      method: 'POST',
      headers: { 'content-type': 'application/x-www-form-urlencoded' },
      body,
      redirect: 'error',
      credentials: 'omit',
    });
  } catch {
    throw new Error('Public Showdown login request failed');
  }
  if (!response.ok) throw new Error(`Public Showdown login failed with HTTP ${response.status}`);
  let text: string;
  try {
    text = await response.text();
  } catch {
    throw new Error('Public Showdown login failed');
  }
  return parseLoginAssertionBody(text);
}

export function buildTrnLine(username: string, assertion: string): string {
  const name = assertValidUsername(username);
  // Real assertions are `tokenData;signature` and tokenData is comma-joined;
  // the server splits /trn on only the first two commas, so commas are fine.
  // Whitespace and `|` would break protocol framing and are rejected.
  if (!assertion || /[\s|\r\n]/.test(assertion)) throw new Error('Invalid login assertion');
  return `|/trn ${name},0,${assertion}`;
}
