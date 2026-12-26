import { useCallback, useEffect, useRef, useState } from 'react'
import { api, ERR, go, Item, Solved, STATUS, pct } from './api'
import { Err, M, Tag, Wait } from './ui'
type Next = { done: false; n: number; target: number; mode: string; correct: number; item: Item } | { done: true; mode: string; total: number; correct: number; minutes: number; skills: { id: string; name: string; correct: number; total: number }[] }
type Result = Solved & { attempt: number; correct: boolean; skill: { id: string; name: string; mastery: number; status: string } }
const letters = 'ABCDEFGHIJ'
export const watch = (v: NonNullable<Solved['video']>) => `#/video/${v.video}/${Math.floor(v.start)}`
export function Options({ options, sel, onSel, res }: { options: string[]; sel: number; onSel?: (n: number) => void; res?: Solved }) {
  return <div className="opts" role="radiogroup" aria-label="Answer choices">{options.map((o, n) => <button key={n} role="radio" aria-checked={sel === n} disabled={!onSel} onClick={() => onSel?.(n)}
    className={'opt' + (res ? n === res.answer ? ' right' : n === sel ? ' wrong' : '' : sel === n ? ' sel' : '')}><kbd>{letters[n]}</kbd><span><M>{o}</M>{res && n === res.answer && <span className="why">Correct answer</span>}{res && n !== res.answer && (n === sel) && <span className="why"><M>{'Your answer. ' + (res.notes[n]?.why || '')}</M></span>}</span></button>)}</div>
}
export const Stem = ({ q }: { q: { stem: string; image?: string; title: string } }) => q.image ? <figure style={{ margin: "14px 0 0" }}><img className="page" src={`/api/paperimg/${q.image}`} alt={q.title} /><figcaption className="soft small">{q.title}</figcaption></figure> : <div className="stem"><M block>{q.stem}</M></div>
export function Solution({ r }: { r: Solved }) {
  return <><ol className="sol">{r.solution.map((s, i) => <li key={i}><M>{s}</M></li>)}</ol><div className="notice"><b>Remember. </b><M>{r.idea}</M></div></>
}
export function Session({ id }: { id: string }) {
  const [q, setQ] = useState<Next | null>(null), [e, setE] = useState(''), [sel, setSel] = useState(-1), [conf, setConf] = useState(0), [hints, setHints] = useState<string[]>([]), [res, setRes] = useState<Result | null>(null), [scratch, setScratch] = useState(''), [err, setErr] = useState(''), [busy, setBusy] = useState(false), [quit, setQuit] = useState(false)
  const t0 = useRef(0), away = useRef(0), hid = useRef(0)
  const load = useCallback(() => { setE(''); api<Next>(`session/${id}/next`).then(d => { setQ(d); setSel(-1); setConf(0); setHints([]); setRes(null); setScratch(''); setErr(''); t0.current = Date.now(); away.current = 0; scrollTo(0, 0) }, x => setE(x.message)) }, [id])
  useEffect(load, [load])
  useEffect(() => { const f = () => { if (document.hidden) hid.current = Date.now(); else if (hid.current) { away.current += Date.now() - hid.current; hid.current = 0 } }; document.addEventListener('visibilitychange', f); return () => document.removeEventListener('visibilitychange', f) }, [])
  const submit = async (pick = sel, skip = false) => {
    if (!q || q.done || busy || (pick < 0 && !skip)) return; setBusy(true)
    try { setRes(await api<Result>(`session/${id}/answer`, { item: q.item.id, chosen: pick, seconds: (Date.now() - t0.current - away.current) / 1000, hints: hints.length, confidence: conf, scratch })); setE('') } catch (x: any) { if (/no longer active|Already answered/.test(x.message)) load(); else setE(x.message) } setBusy(false)
  }
  const hint = () => q && !q.done && hints.length < q.item.nhints && api(`hint/${encodeURIComponent(q.item.id)}/${hints.length}`).then(h => { setE(''); setHints(a => a.length < q.item.nhints && !a.includes(h.hint) ? [...a, h.hint] : a) }, x => setE(x.message))
  useEffect(() => {
    const k = (ev: KeyboardEvent) => {
      if (!q || q.done || ev.ctrlKey || ev.metaKey || ev.altKey || /TEXTAREA|INPUT|SELECT/.test((ev.target as HTMLElement).tagName)) return
      const n = letters.toLowerCase().indexOf(ev.key.toLowerCase())
      if (!res && ev.key.length === 1 && n >= 0 && n < q.item.options.length) setSel(n)
      else if (!res && '123'.includes(ev.key)) setConf(+ev.key)
      else if (!res && ev.key === 'h' && q.mode !== 'diagnostic') hint()
      else if (ev.key === 'Enter' && !ev.repeat && !(ev.target as HTMLElement).closest('a,summary,button:not([role=radio])')) { ev.preventDefault(); res ? load() : submit() }
    }; addEventListener('keydown', k); return () => removeEventListener('keydown', k)
  })
  if (e && !q) return <Err e={e} retry={load} />
  if (!q) return <Wait />
  if (q.done) return <div className="narrow stack"><div className="card stack"><h1>{q.mode === 'diagnostic' ? 'Your starting point is set' : 'Session complete'}</h1>
    {q.total ? <p>{q.correct} of {q.total} correct in {q.minutes} min.{q.mode === 'diagnostic' && ' Your daily plan now follows these answers.'}</p> : <p>Nothing is waiting here right now.</p>}
    {!!q.skills.length && <ul className="list">{q.skills.map(s => <li key={s.id} className="row between"><a href={`#/skill/${s.id}`}>{s.name}</a><span className="num">{s.correct}/{s.total}</span></li>)}</ul>}
    <div className="row"><button className="btn main" onClick={() => go('/')}>Continue today's plan</button><button className="btn" onClick={() => go('/mistakes')}>Review mistakes</button></div></div></div>
  const i = q.item, diag = q.mode === 'diagnostic'
  return <div className="narrow stack"><div className="row between"><span className="soft num">Question {q.n} of {q.target}</span>{quit ? <span className="row small"><span>Forget this session and its answers?</span><button className="btn small" onClick={() => api(`session/${id}/discard`, {}).then(() => go('/practice'), x => setE(x.message))}>Yes, leave</button><button className="btn small" onClick={() => setQuit(false)}>Stay</button></span>
    : <span className="row"><button className="link" onClick={() => setQuit(true)}>Leave without counting</button><button className="link" onClick={() => api(`session/${id}/finish`, {}).then(load, x => setE(x.message))}>End session</button></span>}</div>
    {e && <Err e={e} />}
    <article className="card"><div className="row between small soft"><span>{diag ? 'Diagnostic' : i.why}</span><span>Level {i.level}, about {Math.max(1, Math.round(i.seconds / 60))} min</span></div>
      <Stem q={i} />
      <Options options={i.options} sel={sel} onSel={res ? undefined : setSel} res={res || undefined} />
      {!res && <>{hints.map((h, n) => <div className="notice" key={n}><b>Hint {n + 1}. </b><M>{h}</M></div>)}
        <div className="row"><span className="soft small">How sure are you?</span>{['Guessing', 'Fairly sure', 'Certain'].map((c, n) => <button key={c} className="btn small" aria-pressed={conf === n + 1} style={conf === n + 1 ? { borderColor: 'var(--acc)', background: 'var(--tint)' } : {}} onClick={() => setConf(n + 1)}>{c}</button>)}</div>
        <details><summary className="soft small">Scratch work</summary><textarea aria-label="Scratch work" value={scratch} onChange={x => setScratch(x.target.value)} /></details>
        <div className="row" style={{ marginTop: 14 }}><button className="btn main" disabled={sel < 0 || busy} onClick={() => submit()}>Check answer</button><button className="btn" disabled={busy} onClick={() => { setSel(-1); submit(-1, true) }}>I don't know</button>{!diag && <button className="btn" disabled={hints.length >= i.nhints} onClick={hint}>Hint</button>}</div>
        <p className="soft small">Keys: A to E choose, 1 to 3 confidence, {!diag && 'H hint, '}Enter check</p></>}
    </article>
    {res && <section className="card stack" aria-live="polite"><div className="row between"><h2 style={{ color: res.correct ? 'var(--good)' : 'var(--bad)' }}>{res.correct ? 'Correct' : sel < 0 ? 'Here is how it works' : 'Not quite'}</h2>{!diag && <span className="small"><a href={`#/skill/${res.skill.id}`}>{res.skill.name}</a> <Tag s={res.skill.status}>{STATUS[res.skill.status]} {pct(res.skill.mastery)}</Tag></span>}</div>
      <Solution r={res} />
      {!res.correct && <><label className="row small">What went wrong? <select value={err} onChange={x => { setErr(x.target.value); api(`attempt/${res.attempt}`, { err: x.target.value }).catch(y => setE(y.message)) }}><option value="" disabled>{ERR[res.notes[sel]?.err || ''] ? `Suggested: ${ERR[res.notes[sel]!.err!]}` : 'Choose'}</option>{Object.entries(ERR).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label><p className="soft small">A new version of this question will come back in review.</p></>}
      <div className="row"><button className="btn main" autoFocus onClick={load}>Next question</button>{!res.correct && res.video && <a className="btn" href={watch(res.video)} target="_blank">Watch the explanation</a>}</div></section>}
  </div>
}
