/**
 * Brain capability auth — the OpenTalking brain mints an anonymous uid +
 * HMAC-signed token. Possession of the token authenticates the holder's data
 * (conversations, future documents) and prevents another browser guessing
 * the uid.
 *
 * Used to live as top-level helpers inside App.tsx; extracted in F2 so the
 * App component doesn't carry global cache state.
 */

const AUTH_STORAGE_KEY = "opentalking-auth-v1";

export type BrainAuth = { uid: string; token: string };

let _auth: BrainAuth | null = null;
let _authInFlight: Promise<BrainAuth> | null = null;

// Hydrate from localStorage at module-load time so the first ensureAuth()
// is synchronous (no /auth/anon round-trip) for returning visitors.
(function hydrateAuth() {
  try {
    const raw = window.localStorage.getItem(AUTH_STORAGE_KEY);
    if (raw) {
      const a = JSON.parse(raw) as BrainAuth;
      if (a && a.uid && a.token) _auth = a;
    }
  } catch {
    /* ignore */
  }
})();

/**
 * Mint (or reuse) the anonymous identity. Memoised + in-flight-deduped so
 * concurrent callers share one /auth/anon round-trip.
 */
export async function ensureAuth(brainBase: string): Promise<BrainAuth> {
  if (_auth) return _auth;
  if (_authInFlight) return _authInFlight;
  _authInFlight = (async () => {
    const r = await fetch(`${brainBase}/auth/anon`, { method: "POST" });
    if (!r.ok) throw new Error(`auth/anon failed: ${r.status}`);
    const a = (await r.json()) as BrainAuth;
    _auth = a;
    try {
      window.localStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(a));
    } catch {
      /* ignore */
    }
    return a;
  })();
  try {
    return await _authInFlight;
  } finally {
    _authInFlight = null;
  }
}

/** Synchronous accessor for the cached token (populated by ensureAuth on startup). */
export function getToken(): string {
  return _auth?.token || "";
}

/** Authorization header for direct brain fetches; empty when not yet authenticated. */
export function brainAuthHeaders(): Record<string, string> {
  const t = getToken();
  return t ? { Authorization: `Bearer ${t}` } : {};
}
