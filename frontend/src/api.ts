import { useCallback, useEffect, useState } from 'react'
export async function api<T = any>(path: string, body?: unknown): Promise<T> {
  let r: Response
  try { r = await fetch('/api/' + path, body === undefined ? undefined : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) }
  catch { throw new Error('The app is not responding. Run ./start.sh, then try again.') }
  if (!r.ok) { const e = await r.json().catch(() => null); throw new Error(typeof e?.detail === 'string' ? e.detail : `Request failed (${r.status})`) }
  return r.json()
}
export function useApi<T = any>(path: string | null) {
  const [data, set] = useState<T | null>(null); const [error, fail] = useState('')
  const load = useCallback(() => { if (path) api<T>(path).then(d => { set(d); fail('') }, e => fail(e.message)) }, [path])
  useEffect(() => { set(null); load() }, [load]); return { data, error, reload: load }
}
export const go = (p: string) => { location.hash = p }
export const pct = (x: number) => Math.round(100 * x) + '%'
export const clock = (s: number) => { s = Math.max(0, Math.floor(s)); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), q = String(s % 60).padStart(2, '0'); return h ? `${h}:${String(m).padStart(2, '0')}:${q}` : `${m}:${q}` }
export type Item = { id: string; title: string; level: number; stem: string; options: string[]; nhints: number; image?: string; viz: any; skills: { id: string; name: string }[]; why: string; seconds: number }
export type Seg = { video: string; start: number; end: number | null; title: string; confidence: string }
export type Solved = { answer: number; notes: { why?: string; err?: string }[]; solution: string[]; idea: string; video: Seg | null }
export const STATUS: Record<string, string> = { untested: 'Not tested', weak: 'Weak', learning: 'Learning', mastered: 'Mastered', fading: 'Needs review' }
export const ERR: Record<string, string> = { concept: 'Concept misunderstood', theorem: 'Wrong theorem', coordinates: 'Wrong coordinates', region: 'Wrong region', orientation: 'Orientation', sign: 'Sign', algebra: 'Algebra', prerequisite: 'Earlier calculus', formula: 'Formula recall', misread: 'Misread the question', calculation: 'Calculation', careless: 'Careless slip', time: 'Ran out of time', overconfidence: 'Overconfident', guess: 'Guess' }
