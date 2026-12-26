import { useEffect, useRef, useState } from 'react'
import { api } from './api'
import { Bar, Err, Head, Wait } from './ui'
type Ex = { id: string; section: string; n: number; page: number; image: string; solution: string; name: string; core: boolean; grade?: number; tries?: number; due?: boolean }
const GRADE = ['Wrong', 'Partly right', 'Right']
function useGet(path: string) { const [d, set] = useState<any>(null), [error, setE] = useState(''), [k, setK] = useState(0); useEffect(() => { setE(''); api(path).then(set, x => setE(x.message)) }, [path, k]); return { d, error, reload: () => setK(k + 1) } }

export function BriggsIndex() {
  const { d, error, reload } = useGet('briggs')
  if (error) return <Err e={error} retry={reload} />
  if (!d) return <Wait />
  if (!d.lessons.length) return <Head t="Briggs exercises">The exercise pictures are not on this computer. Run pipeline/briggs.py to create them from your PDF.</Head>
  return <div className="narrow stack"><Head t="Briggs exercises">Solve on paper, compare with the solution, then grade yourself. The recommended ones are closest to the exam.</Head><BriggsRedo />
    <section className="card"><ul className="list">{d.lessons.map((l: any) => <li key={l.lesson}><div className="row between"><a href={`#/briggs/lesson/${l.lesson}`}>{l.lesson}. {l.title}</a><span className="soft small num">{l.done} of {l.core} recommended</span></div><Bar v={l.core ? l.done / l.core : 0} label={l.title} /></li>)}</ul></section></div>
}
export function BriggsRedo() {
  const { d } = useGet('briggs'); if (!d?.redo.length) return null
  return <section className="card"><h2>Briggs exercises to redo: {d.redo.length}</h2><ul className="list">{d.redo.slice(0, 12).map((r: any) => <li key={r.id} className="row between"><a href={`#/briggs/lesson/${r.lesson}/${r.id}`}>{r.section}, exercise {r.n}</a><span className="soft small">{r.name}{r.due ? ', due now' : ', try again tomorrow'}</span></li>)}</ul></section>
}
export function Briggs({ by, id, at }: { by: string; id: string; at?: string }) {
  const { d, error, reload } = useGet(`briggs?${by === 'skill' ? 'skill' : 'lesson'}=${id}`), [all, setAll] = useState(false), [cur, setCur] = useState(''), [show, setShow] = useState(false), [G, setG] = useState<Record<string, number>>({}), [e, setE] = useState(''), [busy, setBusy] = useState(false), t0 = useRef(Date.now())
  const list: Ex[] = d ? d.exercises.filter((x: Ex) => all || x.core || x.id === at) : [], g = (x: Ex) => G[x.id] ?? x.grade
  useEffect(() => { if (d && !cur && list.length) setCur((at && list.find(x => x.id === at)?.id) || (list.find(x => g(x) !== 2) || list[0]).id) }, [d])
  if (error) return <Err e={error} retry={reload} />
  if (!d) return <Wait />
  const k = Math.max(0, list.findIndex(x => x.id === cur)), x = list[k]
  const open = (y?: Ex) => { if (y) { setCur(y.id); setShow(false); t0.current = Date.now(); scrollTo(0, 0) } }
  const grade = async (n: number) => { setBusy(true); setE(''); try { await api('briggs', { ex: x.id, grade: n, seconds: (Date.now() - t0.current) / 1000 }); setG({ ...G, [x.id]: n }); k + 1 < list.length ? open(list[k + 1]) : setShow(false) } catch (y: any) { setE(y.message) } setBusy(false) }
  return <div className="narrow stack"><Head t={d.title}>Briggs exercises. Work on paper before you open the solution.</Head>{e && <Err e={e} />}
    {!x ? <div className="card"><p>No recommended exercise here.</p><button className="btn" onClick={() => setAll(true)}>Show all exercises</button></div> : <>
      <article className="card stack"><div className="row between small soft"><span>Section {x.section}, exercise {x.n}. {x.name}</span><span>Page {x.page - 26}</span></div>
        <img className="page fit" src={`/api/briggsimg/${x.image}`} alt={`Briggs ${x.section}, exercise ${x.n}`} />
        {!show ? <div className="row"><button className="btn main" onClick={() => setShow(true)}>Show the solution</button><button className="btn" disabled={k + 1 >= list.length} onClick={() => open(list[k + 1])}>Skip</button></div> : <>
          <h3>Solution</h3><img className="page" src={`/api/briggsimg/${x.solution}`} alt={`Solution of ${x.section}, exercise ${x.n}`} />
          <div className="row" role="group" aria-label="Grade yourself"><span>How did you do?</span>{[2, 1, 0].map(n => <button key={n} className={n === 2 ? 'btn main' : 'btn'} disabled={busy} onClick={() => grade(n)}>{GRADE[n]}</button>)}</div></>}</article>
      <section className="card stack"><div className="row between"><h2>{all ? 'All exercises' : 'Recommended'}</h2><button className="link" onClick={() => setAll(!all)}>{all ? 'Show recommended only' : `Show all ${d.exercises.length}`}</button></div>
        <div className="bcells">{list.map(y => <button key={y.id} className={'cell' + (g(y) === 2 ? ' ok' : g(y) != null ? ' no' : '')} aria-current={y.id === x.id || undefined} title={g(y) != null ? GRADE[g(y)!] : 'Not tried'} onClick={() => open(y)}>{list[0].section !== list[list.length - 1].section ? `${y.section}: ${y.n}` : y.n}</button>)}</div><p className="soft small">Green is right, red needs another try.</p></section></>}
    <div className="row">{by === 'lesson' ? <a className="btn" href={`#/lesson/${id}`}>Back to the lesson</a> : <a className="btn" href={`#/skill/${id}`}>Back to the skill</a>}<a className="btn" href="#/briggs">All lessons</a></div></div>
}
