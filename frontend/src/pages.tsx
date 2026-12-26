import { useEffect, useMemo, useRef, useState } from 'react'
import { api, clock, ERR, go, pct, Seg, STATUS, useApi } from './api'
import { BriggsRedo } from './briggs'
import { Options, Solution, Stem, watch } from './question'
import { Bar, Err, Head, M, Tag, Wait } from './ui'
import { Viz, vizFor } from './viz'

export async function begin(b: object, fail: (e: string) => void) { try { go(`/session/${(await api('session', b)).id}`) } catch (x: any) { fail(x.message) } }
const when = (s: string) => new Date(s).toLocaleString(undefined, { weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })

export function Today() {
  const { data: d, error, reload } = useApi('today'), [e, setE] = useState(''), [edit, setEdit] = useState(false)
  if (error) return <Err e={error} retry={reload} />
  if (!d) return <Wait />
  const p = d.plan, next = p.steps.find((s: any) => !s.done)
  const run = (s: any) => s.kind === 'lesson' ? go(`/lesson/${s.lesson}`) : s.kind === 'mock' ? go('/exams') : begin({ mode: s.kind, skill: s.skill, target: s.target || 24, step: s.id }, setE)
  const n = d.week.reduce((a: number, x: any) => a + x.n, 0), c = d.week.reduce((a: number, x: any) => a + x.c, 0)
  return <div className="stack">{e && <Err e={e} />}
    <section className="card hero"><div><h1>{next ? next.title : "Today's plan is done"}</h1><p className="soft">{next ? <>{next.detail.replace(/\.$/, '')}. About {next.minutes} minutes.</> : 'Stop here. Rest and sleep help you remember more than extra questions tonight.'}</p></div>
      {next ? <button className="btn main big" onClick={() => run(next)}>START TODAY'S TRAINING</button> : <button className="btn" onClick={() => begin({ mode: 'mixed', target: 10 }, setE)}>Practice a little more</button>}</section>
    <div className="grid2"><section className="card"><div className="row between"><h2>Today</h2><span className="soft small">{p.minutes ? `${Math.floor(p.minutes / 60) ? Math.floor(p.minutes / 60) + ' h ' : ''}${p.minutes % 60} min left` : 'Finished'}</span></div>
      <ul className="list">{p.steps.map((s: any) => <li key={s.id} className="step"><span className={'dot' + (s.done ? ' done' : '')} aria-label={s.done ? 'Done' : 'To do'}>{s.done && '✓'}</span><div><div className={s.done ? 'done-t' : ''}>{s.title}</div><div className="soft small">{s.detail}</div></div><button className="btn small" onClick={() => run(s)}>{s.done ? 'Again' : `${s.minutes} min`}</button></li>)}</ul>
      {p.behind && <div className="notice warn">At {p.hours} hours a day the remaining lessons will not fit before the exam. Add study time or skip lessons you already master.</div>}</section>
      <div className="stack"><section className="card"><h2><span className="num">{p.days_left}</span> days to the exam</h2><p className="soft small">{when(p.exam)}. {d.format.questions} questions, no calculator, {d.format.pass_pct}% to pass, one attempt.</p>
        {edit ? <form className="stack" onSubmit={x => { x.preventDefault(); const f = new FormData(x.currentTarget); api('settings', { exam: f.get('exam'), hours: +f.get('hours')!, days: +f.get('days')! }).then(() => { setEdit(false); reload() }, y => setE(y.message)) }}>
          <label>Exam date and time<input name="exam" type="datetime-local" list="sessions" defaultValue={p.exam.slice(0, 16)} required /></label><div className="row">{d.sessions.map((s: string) => <button type="button" className="btn small" key={s} onClick={x => { (x.currentTarget.form!.elements.namedItem('exam') as HTMLInputElement).value = s }}>{when(s)}</button>)}</div>
          <label>Finish the course in <input name="days" type="number" min="0" max="120" defaultValue={p.plan_days} required /> days</label><div className="row">{[7, 14, 21, 0].map(n => <button type="button" className="btn small" key={n} onClick={x => { (x.currentTarget.form!.elements.namedItem('days') as HTMLInputElement).value = String(n) }}>{n ? `${n} days` : 'Until the exam'}</button>)}</div><p className="soft small">Zero spreads the lessons over the time left. A 7-day plan covers all 37 lessons only with long days.</p>
          <label>Study hours a day <input name="hours" type="number" min=".5" max="14" step=".5" defaultValue={p.hours} required /></label><button className="btn main">Save</button></form> : <button className="link" onClick={() => setEdit(true)}>Change date, pace or hours</button>}</section>
        <section className="card stack"><h2>Where you stand</h2><div className="row between"><span>{d.tier}</span><a href="#/progress">See the evidence</a></div><div><Bar v={d.counts.mastered / d.counts.total} label="Skills mastered" /><p className="soft small">{d.counts.mastered} of {d.counts.total} skills mastered, {d.counts.tested} tested. {p.phase}.</p></div>
          {n > 0 && <p className="soft small">Last 7 days: {n} questions, {Math.round(100 * c / n)}% correct.</p>}</section>
        {d.weak.length > 0 && <section className="card"><h2>Work on these first</h2><ul className="list">{d.weak.map((w: any) => <li key={w.id} className="row between"><a href={`#/skill/${w.id}`}>{w.name}</a><Tag s={w.status}>{pct(w.mastery)}</Tag></li>)}</ul></section>}</div></div></div>
}

export function Learn() {
  const { data: d, error, reload } = useApi('course'), [q, setQ] = useState(''), [hits, setHits] = useState<any[] | null>(null)
  useEffect(() => { if (q.trim().length < 3) { setHits(null); return } let on = true; const t = setTimeout(() => api('search?q=' + encodeURIComponent(q)).then(h => { if (on) setHits(h) }, () => { if (on) setHits([]) }), 250); return () => { on = false; clearTimeout(t) } }, [q])
  if (error) return <Err e={error} retry={reload} />
  if (!d) return <Wait />
  const by = (n: number) => d.skills.filter((s: any) => s.lesson === n)
  return <><Head t="Learn">The 37 lessons of Purdue's official schedule, with the matching Chenflix lecture for each.</Head>
    <input style={{ width: '100%' }} type="search" placeholder="Search everything said in the lectures" aria-label="Search lectures" value={q} onChange={x => setQ(x.target.value)} />
    {hits ? <section className="card" style={{ marginTop: 18 }}>{hits.length ? hits.map((h, i) => <a key={i} className="line" style={{ textDecoration: 'none', color: 'inherit' }} href={`#/video/${h.video}/${Math.floor(h.t)}`}><span className="soft num">{clock(h.t)}</span><span>{h.text} <span className="soft small">{h.title}</span></span></a>) : <p className="soft">No lecture mentions that. Try a shorter word.</p>}</section> :
      <div className="stack" style={{ marginTop: 18 }}>{d.areas.map((a: string) => { const ss = d.skills.filter((s: any) => s.area === a), ls = [...new Set<number>(ss.map((s: any) => s.lesson))].sort((x, y) => x - y)
        return <section className="card" key={a}><div className="row between"><h2>{a}</h2><span className="soft small">{ss.filter((s: any) => s.status === 'mastered').length} of {ss.length} skills mastered</span></div><ul className="list">{ls.map(n => <li key={n}>{n > 0 && <a href={`#/lesson/${n}`}><b>{n}.</b> {d.lessons.find((l: any) => l.lesson === n)?.title}</a>}<div className="row" style={{ marginTop: 6 }}>{by(n).filter((s: any) => s.area === a).map((s: any) => <a key={s.id} href={`#/skill/${s.id}`} style={{ textDecoration: 'none' }}><Tag s={s.status}>{s.name}</Tag></a>)}</div></li>)}</ul></section> })}
        <section className="card"><h2>Exam review lectures</h2><ul className="list">{d.lessons.filter((l: any) => !l.lesson).map((l: any) => <li key={l.video}><a href={`#/video/${l.video}/0`}>{l.title}</a></li>)}</ul></section></div>}</>
}

function SkillCard({ s, open }: { s: any; open?: boolean }) {
  const [show, setShow] = useState(false), v: Seg | undefined = s.videos?.[0], kind = vizFor(s.id)
  return <section className="card stack"><div className="row between"><h2>{s.name}</h2><Tag s={s.status}>{STATUS[s.status]}</Tag></div><p>{<M>{s.explain}</M>}</p>{s.relation && <M block>{'$$' + s.relation.replace(/^\$|\$$/g, '').replace(/\$([^$]*)\$?$/, '\\text{$1}') + '$$'}</M>}
    <div className="notice warn"><b>Common trap. </b><M>{s.trap}</M></div>{kind && <Viz kind={kind} />}
    {v && <a className="btn" style={{ justifySelf: 'start' }} href={watch(v)}>Watch {v.end ? `${Math.max(1, Math.round((v.end - v.start) / 60))} min` : 'the lecture'} from {clock(v.start)}</a>}{s.videos?.length > 1 && <details><summary className="soft">More clips ({s.videos.length - 1})</summary><ul className="list">{s.videos.slice(1, 9).map((x: any, i: number) => <li key={i}><a href={watch(x)}>{x.title}</a> <span className="soft small">{x.lecture}, {clock(x.start)}</span></li>)}</ul></details>}
    {s.book && <p className="soft small">Briggs section {s.book.section}, page {s.book.page} (page {s.book.pdf} of the PDF).</p>}
    {s.example && <div><h3>Worked example</h3><div className="stem"><M block>{s.example.stem}</M></div>{show || open ? <><Options options={s.example.options} sel={-1} res={s.example} /><Solution r={s.example} /></> : <button className="btn" onClick={() => setShow(true)}>Try it, then show the solution</button>}</div>}</section>
}
export function Lesson({ n }: { n: string }) {
  const { data: d, error, reload } = useApi(`lesson/${n}`), [e, setE] = useState('')
  if (error) return <Err e={error} retry={reload} />
  if (!d) return <Wait />
  const known = d.skills.every((s: any) => s.status === 'mastered')
  return <div className="narrow stack"><Head t={d.lesson.title}>Lesson {n}. {known ? 'You already master this. A quick check is enough.' : 'Read, try each example, then practice without help.'}</Head>{e && <Err e={e} />}{d.skills.map((s: any) => <SkillCard key={s.id} s={s} />)}
    <div className="row"><button className="btn main" onClick={() => begin({ mode: 'lesson', lesson: +n, target: Math.max(6, d.skills.length * 3), step: `lesson-${n}` }, setE)}>Practice this lesson</button><a className="btn" href={`#/briggs/lesson/${n}`}>Briggs exercises</a><a className="btn" href={`#/video/${d.lesson.video}/0`}>Full lecture</a>{d.next && <a className="btn" href={`#/lesson/${d.next}`}>Next lesson</a>}</div></div>
}
export function Skill({ id }: { id: string }) {
  const { data: d, error, reload } = useApi('course'), [e, setE] = useState('')
  if (error) return <Err e={error} retry={reload} />
  if (!d) return <Wait />
  const s = d.skills.find((x: any) => x.id === id); if (!s) return <Err e="This skill does not exist." />
  const pre = s.prereqs.map((p: string) => d.skills.find((x: any) => x.id === p))
  return <div className="narrow stack">{e && <Err e={e} />}<SkillCard s={s} /><section className="card stack"><h2>Your evidence</h2>{s.evidence > 0 && <Bar v={s.mastery} label="Mastery" />}
    <p className="soft">{s.evidence ? <>Estimate {pct(s.mastery)}. Solved alone: {s.families} question types on {s.days} days, {s.high} at exam level or harder.{s.retention != null && ` Expected recall now: ${pct(s.retention)}.`}</> : 'No answers yet.'}</p><p className="soft small">Mastery needs unaided success on three question types, on two different days, with at least one at exam level.</p>
    {pre.length > 0 && <div className="row"><span className="soft">Builds on</span>{pre.map((p: any) => <a key={p.id} href={`#/skill/${p.id}`} style={{ textDecoration: 'none' }}><Tag s={p.status}>{p.name}</Tag></a>)}</div>}
    <div className="row"><button className="btn main" disabled={!s.families_available} onClick={() => begin({ mode: 'skill', skill: id, target: 8 }, setE)}>Practice this skill</button>{s.purdue > 0 && <button className="btn" onClick={() => begin({ mode: 'purdue', skill: id, target: Math.min(8, s.purdue) }, setE)}>Purdue questions ({s.purdue})</button>}{s.lesson > 0 && <a className="btn" href={`#/briggs/skill/${id}`}>Briggs exercises</a>}{s.lesson > 0 && <a className="btn" href={`#/lesson/${s.lesson}`}>Open lesson {s.lesson}</a>}</div>{!s.families_available && <p className="soft small">No verified questions exist for this skill yet.</p>}</section></div>
}

export function Practice() {
  const { data: d, error, reload } = useApi('course'), [e, setE] = useState(''), [skill, setSkill] = useState('')
  if (error) return <Err e={error} retry={reload} />
  if (!d) return <Wait />
  const modes = [['mixed', 'Mixed practice', 'Skills you have met, in random order. Best for remembering.', 12], ['review', 'Review mistakes', 'New versions of the question types you missed.', 12], ['transfer', 'Unfamiliar problems', 'Known ideas in a form you have not seen.', 6], ['purdue', 'Past Purdue questions', 'Original exam questions. The held-out finals are never used here.', 8]] as const
  return <><Head t="Practice">Not sure what to choose? Today's plan already picks for you.</Head>{e && <Err e={e} />}<section className="card"><ul className="list">{modes.map(([m, t, x, n]) => <li key={m} className="row between"><div><h3>{t}</h3><span className="soft small">{x}</span></div><button className="btn" onClick={() => begin({ mode: m, target: n }, setE)}>Start {n}</button></li>)}
    <li className="row between"><div><h3>Briggs exercises</h3><span className="soft small">Textbook problems on paper, with the full solution to compare.</span></div><a className="btn" href="#/briggs">Choose a lesson</a></li>
    <li className="row between"><div style={{ flex: 1 }}><h3>One skill</h3><select aria-label="Skill" style={{ width: '100%', maxWidth: 420, marginTop: 6 }} value={skill} onChange={x => setSkill(x.target.value)}><option value="">Choose a skill</option>{d.areas.map((a: string) => <optgroup key={a} label={a}>{d.skills.filter((s: any) => s.area === a && s.families_available).map((s: any) => <option key={s.id} value={s.id}>{s.name}</option>)}</optgroup>)}</select></div><button className="btn" disabled={!skill} onClick={() => begin({ mode: 'skill', skill, target: 8 }, setE)}>Start 8</button></li></ul></section>
    <p style={{ marginTop: 18 }}><a href="#/mistakes">Open the mistake notebook</a></p></>
}
export function Mistakes() {
  const { data: d, error, reload } = useApi('mistakes'), [e, setE] = useState('')
  if (error) return <Err e={error} retry={reload} />
  if (!d) return <Wait />
  const open = d.mistakes.filter((m: any) => !m.resolved)
  return <div className="narrow stack"><Head t="Things I keep getting wrong">A mistake closes after two unaided successes on new versions, on two different days.</Head>{e && <Err e={e} />}<BriggsRedo />
    {!d.mistakes.length ? <div className="card"><p>No mistakes recorded yet. They will collect here with their solutions.</p><a className="btn main" href="#/">Go to today's plan</a></div> : <>{open.some((m: any) => m.due) && <button className="btn main" style={{ justifySelf: 'start' }} onClick={() => begin({ mode: 'review', target: 12 }, setE)}>Practice new versions</button>}
      {d.patterns.length > 0 && <section className="card"><h2>Patterns</h2><ul className="list">{d.patterns.slice(0, 6).map((p: any) => <li key={p.err}><div className="row between"><span>{ERR[p.err] || p.err}</span><span className="num">{p.count}</span></div><span className="soft small">{p.areas.join(', ')}</span></li>)}</ul></section>}
      <section className="card"><h2>Open: {open.length}</h2><ul className="list">{d.mistakes.map((m: any) => <li key={m.family}><details><summary><b>{m.title}</b> <Tag s={m.resolved ? 'mastered' : m.count > 1 ? 'weak' : 'learning'}>{m.resolved ? 'Fixed' : `Missed ${m.count}, fixed ${m.fixed_days} of 2`}</Tag></summary><Stem q={m.q} /><Options options={m.q.options} sel={m.chosen} res={m.q} /><Solution r={m.q} />{m.q.video && <a className="btn" href={watch(m.q.video)}>Watch the explanation</a>}
        <textarea aria-label="Your note" placeholder="In your own words: what will you do differently?" defaultValue={m.note} onBlur={x => api(`attempt/${m.attempt}`, { note: x.target.value }).catch(y => setE(y.message))} /></details></li>)}</ul></section></>}</div>
}

export function Exams() {
  const { data: d, error, reload } = useApi('exams'), [e, setE] = useState(''), [ask, setAsk] = useState('')
  if (error) return <Err e={error} retry={reload} />
  if (!d) return <Wait />
  const start = (b: object) => api('exam', b).then(x => go(`/exam/${x.id}`), x => setE(x.message)), live = d.history.find((h: any) => !h.finished)
  const Row = ({ p }: { p: any }) => <li className="row between"><div>{p.title}<div className="soft small">{p.n} questions, {p.minutes} min. <a href={p.source} target="_blank">Original PDF</a></div></div>{ask === p.id ? <span className="row small"><span>Opening it shows the questions, so this final can be held out only once.</span><button className="btn small main" onClick={() => start({ kind: 'paper', ref: p.id })}>Open it</button><button className="btn small" onClick={() => setAsk('')}>Not now</button></span> : <button className="btn" onClick={() => p.heldout && !p.taken && !p.seen ? setAsk(p.id) : start({ kind: 'paper', ref: p.id })}>{p.taken ? 'Take again' : 'Start'}</button>}</li>
  return <><Head t="Exams">The credit exam has {d.format.questions} questions, no calculator, and a pass mark of {d.format.pass_pct}%. Sessions are two hours long.</Head>{e && <Err e={e} />}
    {live && <div className="notice row between"><span>{live.title} is still running.</span><span className="row"><button className="btn" onClick={() => api(`exam/${live.id}/discard`, {}).then(reload, x => setE(x.message))}>Skip, do not count it</button><a className="btn main" href={`#/exam/${live.id}`}>Continue</a></span></div>}
    <div className="stack"><section className="card"><ul className="list"><li className="row between"><div><h3>Full mock exam</h3><span className="soft small">20 questions never shown in practice, 120 minutes</span></div><button className="btn main" onClick={() => start({ kind: 'mock' })}>Start</button></li><li className="row between"><div><h3>Final boss</h3><span className="soft small">20 of the least familiar problems, 120 minutes</span></div><button className="btn" onClick={() => start({ kind: 'boss' })}>Start</button></li></ul></section>
      {d.papers.some((p: any) => p.heldout) && <section className="card"><h2>Held-out Purdue finals</h2><p className="soft">Real finals kept out of all practice. Only the first sitting counts as evidence, so save them for the last week.</p><ul className="list">{d.papers.filter((p: any) => p.heldout).map((p: any) => <Row key={p.id} p={p} />)}</ul></section>}
      {d.papers.some((p: any) => !p.heldout) && <section className="card"><h2>Past Purdue exams</h2>{['Guide', 'Final', '1', '2'].map(k => { const ps = d.papers.filter((p: any) => !p.heldout && p.exam === k); return ps.length > 0 && <details key={k}><summary><b>{k === 'Guide' ? 'Practice problems from the credit exam study guide (2011)' : k === 'Final' ? 'Finals' : `Exam ${k}`}</b> <span className="soft">({ps.length})</span></summary><ul className="list">{ps.map((p: any) => <Row key={p.id} p={p} />)}</ul></details> })}</section>}
      {d.topics?.length > 0 && <section className="card"><h2>What past exams asked</h2><p className="soft">Counted from {d.topic_total} published questions. The past does not predict your exam.</p><details><summary><b>All topics</b></summary><table><thead><tr><th>Skill</th><th>All years</th><th>Since 2022</th></tr></thead><tbody>{d.topics.map((t: any) => <tr key={t.id}><td><a href={`#/skill/${t.id}`}>{t.name}</a></td><td className="num">{t.n}</td><td className="num">{t.recent}</td></tr>)}</tbody></table></details></section>}
      {d.history.some((h: any) => h.finished) && <section className="card"><h2>Your results</h2><table><tbody>{d.history.filter((h: any) => h.finished).map((h: any) => <tr key={h.id}><td><a href={`#/exam/${h.id}`}>{h.title}</a></td><td className="soft small">{new Date(h.finished * 1000).toLocaleDateString()}</td><td className="num"><b>{Math.round(h.score)}%</b></td></tr>)}</tbody></table></section>}</div></>
}
export function Exam({ id }: { id: string }) {
  const { data, error, reload } = useApi(`exam/${id}`), [d, setD] = useState<any>(null), [k, setK] = useState(0), [ans, setAns] = useState<Record<string, number>>({}), [flags, setFlags] = useState<string[]>([]), [left, setLeft] = useState(0), [e, setE] = useState(''), [ask, setAsk] = useState(''), gone = useRef(false)
  const times = useRef<Record<string, number>>({}), end = useRef(0), cur = useRef(''), latest = useRef({ ans, flags }); latest.current = { ans, flags }
  useEffect(() => { if (data) { setD(data); setAns(data.answers); setFlags(data.flags); times.current = data.times; end.current = Date.now() + data.left * 1000; setLeft(data.left) } }, [data])
  const live = d && !d.finished; cur.current = d?.questions[k]?.id
  const skip = () => { gone.current = true; api(`exam/${id}/discard`, {}).then(() => go('/exams'), x => { gone.current = false; setE(x.message) }) }
  const save = async () => gone.current ? undefined : api(`exam/${id}/save`, { answers: latest.current.ans, flags: latest.current.flags, times: times.current }).then(() => setE(''), x => { if (!gone.current && !/is finished|Time is up/.test(x.message)) setE(x.message) })
  const submit = async () => { await save(); try { setD(await api(`exam/${id}/submit`, {})); setAsk(''); setE(''); scrollTo(0, 0) } catch (x: any) { setE(x.message) } }
  useEffect(() => { if (!live) return; let n = 0; const t = setInterval(() => { const l = (end.current - Date.now()) / 1000; setLeft(l); if (cur.current) times.current[cur.current] = (times.current[cur.current] || 0) + 1; if (l <= 0) { clearInterval(t); submit() } else if (++n % 15 === 0) save() }, 1000); return () => clearInterval(t) }, [live])
  useEffect(() => { if (live) save() }, [ans, flags])
  const list = d?.questions
  useEffect(() => { if (!live) return; const h = (x: KeyboardEvent) => { if (x.ctrlKey || x.metaKey || x.altKey) return; const q = list[k], n = 'abcdefghij'.indexOf(x.key.toLowerCase()); if (x.key === 'ArrowRight') setK(Math.min(list.length - 1, k + 1)); else if (x.key === 'ArrowLeft') setK(Math.max(0, k - 1)); else if (x.key === 'm') setFlags(f => f.includes(q.id) ? f.filter(y => y !== q.id) : [...f, q.id]); else if (x.key.length === 1 && n >= 0 && n < q.options.length) setAns(a => ({ ...a, [q.id]: n })) }; addEventListener('keydown', h); return () => removeEventListener('keydown', h) })
  if (error) return <Err e={error} retry={reload} />
  if (!d) return <Wait />
  const q = list[k], fin = !!d.finished, img = !!q.image, ok = (x: any) => (x.accept || [x.answer]).includes(ans[x.id])
  return <div className="stack">{e && <Err e={e} />}{fin && <section className="card stack"><h1>{d.title}: {Math.round(d.score)}%</h1><p>{d.score >= d.pass_pct ? `Above the ${d.pass_pct}% pass mark on this paper.` : `Below the ${d.pass_pct}% pass mark.`} {list.filter(ok).length} of {list.length} correct.</p>
    {d.skills?.some((s: any) => s.correct < s.total) && <><h2>Repair these next</h2><ul className="list">{d.skills.filter((s: any) => s.correct < s.total).map((s: any) => <li key={s.id} className="row between"><a href={`#/skill/${s.id}`}>{s.name}</a><span className="num">{s.correct}/{s.total}</span></li>)}</ul></>}<a className="btn main" style={{ justifySelf: 'start' }} href="#/">Back to today's plan</a>{ask === 'skip' ? <div className="row small"><span>Remove this result and everything it changed in your progress?</span><button className="btn small" onClick={skip}>Yes, remove it</button><button className="btn small" onClick={() => setAsk('')}>Keep it</button></div> : <button className="link" style={{ justifySelf: 'start' }} onClick={() => setAsk('skip')}>I was only looking, remove this result</button>}</section>}
    <div className="exam"><article className="card"><div className="row between"><b>Question {k + 1} of {list.length}</b>{live ? <button className="btn small" aria-pressed={flags.includes(q.id)} onClick={() => setFlags(f => f.includes(q.id) ? f.filter(y => y !== q.id) : [...f, q.id])}>{flags.includes(q.id) ? 'Marked' : 'Mark for later'}</button> : <span className="soft small num">{clock(d.times[q.id] || 0)} spent</span>}</div>
      {img ? <img className="page" style={{ marginTop: 12 }} src={`/api/paperimg/${q.image}`} alt={`Question ${q.n} from the original exam paper`} /> : <div className="stem"><M block>{q.stem}</M></div>}
      <Options options={q.options} sel={ans[q.id] ?? -1} onSel={live ? n => setAns(a => ({ ...a, [q.id]: n })) : undefined} res={fin ? (img ? { answer: q.answer, notes: [], solution: [], idea: '', video: null } : q) : undefined} />
      {fin && !img && <Solution r={q} />}{fin && img && q.steps?.length > 0 && <ol className="sol">{q.steps.map((s: string, i: number) => <li key={i}><M>{s}</M></li>)}</ol>}{fin && img && q.note && <div className="notice warn">{q.note}</div>}{fin && img && <p className="soft small">Answer from Purdue's official key. {q.agrees ? 'The steps above were written by an AI that reached the same answer without seeing the key.' : 'No matching worked solution is available, so only the official letter is shown.'} {q.skills?.length ? <>Skill: <a href={`#/skill/${q.skills[0].id}`}>{q.skills[0].name}</a></> : null}</p>}
      <div className="row between"><button className="btn" disabled={!k} onClick={() => setK(k - 1)}>Previous</button><button className="btn" disabled={k === list.length - 1} onClick={() => setK(k + 1)}>Next</button></div></article>
      <aside className="card sheet">{live && <div role="timer" className="num" style={{ fontSize: '1.4rem', fontWeight: 600, color: left < 300 ? 'var(--bad)' : undefined }}>{clock(left)}</div>}<div className="cells">{list.map((x: any, n: number) => <button key={x.id} aria-label={`Question ${n + 1}`} className={'cell num' + (n === k ? ' cur' : '') + (fin ? ok(x) ? ' ok' : ' no' : ans[x.id] != null ? ' a' : '') + (flags.includes(x.id) ? ' f' : '')} onClick={() => setK(n)}>{n + 1}</button>)}</div>
        {live && (ask === 'skip' ? <div className="stack"><span className="small">Leave now? Your answers here are deleted and nothing counts.</span><button className="btn main" onClick={skip}>Yes, skip it</button><button className="btn" onClick={() => setAsk('')}>Keep working</button></div> : ask ? <div className="stack"><span className="small">{list.length - Object.keys(ans).length} unanswered. Submit now?</span><button className="btn main" onClick={submit}>Submit exam</button><button className="btn" onClick={() => setAsk('')}>Keep working</button></div> : <div className="stack"><button className="btn main" onClick={() => setAsk('done')}>Finish</button><button className="btn" onClick={() => setAsk('skip')}>Skip, just looking</button></div>)}</aside></div></div>
}

export function Progress() {
  const { data: d, error, reload } = useApi('progress')
  if (error) return <Err e={error} retry={reload} />
  if (!d) return <Wait />
  return <><Head t={`Readiness: ${d.tier}`}>Based only on your own answers. It describes practice performance and cannot predict the real exam.</Head><div className="stack"><section className="card"><h2>What is still missing</h2><ul className="list">{d.checks.map((c: any) => <li key={c.name} className="step"><span className={'dot' + (c.ok ? ' done' : '')} aria-label={c.ok ? 'Met' : 'Not met'}>{c.ok && '✓'}</span><span>{c.name}</span><span className="soft num">{c.value}</span></li>)}</ul></section>
    <section className="card"><h2>By area</h2><table><thead><tr><th>Area</th><th>Demonstrated</th><th>Tested</th><th>Mastered</th></tr></thead><tbody>{d.areas.map((a: any) => <tr key={a.area}><td>{a.area}</td><td><Bar v={a.mastery} label={a.area} /></td><td className="num">{a.tested}/{a.total}</td><td className="num">{a.mastered}/{a.total}</td></tr>)}</tbody></table></section>
    <section className="card"><h2>Confidence check</h2>{[1, 2, 3].some(k => d.calibration[k][1]) ? <table><tbody>{['Guessing', 'Fairly sure', 'Certain'].map((t, i) => <tr key={t}><td>{t}</td><td className="num">{d.calibration[i + 1][1] ? `${d.calibration[i + 1][0]}% correct` : 'No answers'}</td><td className="soft num">{d.calibration[i + 1][1]} answers</td></tr>)}</tbody></table> : <p className="soft">Say how sure you are when you answer. This will show whether "certain" really means correct.</p>}{d.spread != null && <p className="soft">Your last full exams differ by {d.spread} points.</p>}</section><p><a href="#/mistakes">Open the mistake notebook</a></p></div></>
}

export function Video({ v, t }: { v: string; t: number }) {
  const { data: d, error, reload } = useApi(`video/${v}/info`), ref = useRef<HTMLVideoElement>(null), [now, setNow] = useState(0), [f, setF] = useState(''), [rate, setRate] = useState(1), last = useRef(0)
  const lines = useMemo(() => d?.transcript.filter((s: any) => s.text.toLowerCase().includes(f.toLowerCase())) || [], [d, f])
  const seek = (s: number) => { if (ref.current) { ref.current.currentTime = s; ref.current.play().catch(() => { }) } }
  useEffect(() => { if (ref.current && ref.current.readyState) ref.current.currentTime = t }, [t])
  if (error) return <Err e={error} retry={reload} />
  if (!d) return <Wait />
  const cur = d.transcript.findLastIndex?.((s: any) => s.t <= now)
  return <><Head t={d.lesson.title} /><div className="vgrid"><div className="stack">{d.available ? <video ref={ref} controls src={`/api/video/${v}`} onLoadedMetadata={x => { x.currentTarget.currentTime = t || d.position; x.currentTarget.playbackRate = rate }} onTimeUpdate={x => { const c = x.currentTarget.currentTime; setNow(c); if (Math.abs(c - last.current) > 10) { last.current = c; api(`video/${v}/position`, { pos: c }).catch(() => { }) } }} /> : <div className="notice bad">The lecture file was not found. Set FORGE_VIDEO to your Chenflix folder and restart.</div>}
    <div className="row"><span className="soft small">Speed</span>{[1, 1.25, 1.5, 1.75, 2].map(r => <button key={r} className="btn small" aria-pressed={rate === r} style={rate === r ? { borderColor: 'var(--acc)', background: 'var(--tint)' } : {}} onClick={() => { setRate(r); if (ref.current) ref.current.playbackRate = r }}>{r}x</button>)}{d.lesson.lesson && <a href={`#/lesson/${d.lesson.lesson}`}>Go to the lesson</a>}</div>
    {d.chapters.length > 0 && <section className="card"><h2>Jump to a topic</h2>{d.chapters.map((c: any, i: number) => <button className="line" key={i} onClick={() => seek(c.start)}><span className="soft num">{clock(c.start)}</span><span>{c.name}</span></button>)}</section>}</div>
    <aside className="card side"><input type="search" style={{ width: '100%', marginBottom: 8 }} placeholder="Search this lecture" aria-label="Search this lecture" value={f} onChange={x => setF(x.target.value)} />{d.transcript.length ? lines.map((s: any) => <button className={'line' + (d.transcript[cur] === s ? ' now' : '')} key={s.t} onClick={() => seek(s.t)}><span className="soft num">{clock(s.t)}</span><span>{s.text}</span></button>) : <p className="soft">No transcript for this lecture yet. Use the topics on the left.</p>}<p className="soft small">Automatic transcript. Formulas may be misheard.</p></aside></div></>
}
