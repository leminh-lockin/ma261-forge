import { Component, ReactNode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Exam, Exams, Learn, Lesson, Mistakes, Practice, Progress, Skill, Today, Video } from './pages'
import { Session } from './question'
import { Briggs, BriggsIndex } from './briggs'
import { Err } from './ui'
import './style.css'
class Guard extends Component<{ children: ReactNode }, { e: string }> { state = { e: '' }; static getDerivedStateFromError(e: Error) { return { e: e.message } } render() { return this.state.e ? <Err e={`This page could not be shown: ${this.state.e}`} retry={() => location.reload()} /> : this.props.children } }
const TABS = [['', 'Today'], ['learn', 'Learn'], ['practice', 'Practice'], ['exams', 'Exams'], ['progress', 'Progress']]
const OWNER: Record<string, string> = { lesson: 'learn', skill: 'learn', video: 'learn', session: 'practice', mistakes: 'practice', briggs: 'practice', exam: 'exams' }
function App() {
  const [h, setH] = useState(location.hash); const [dark, setDark] = useState(document.documentElement.dataset.theme === 'dark')
  useEffect(() => { const f = () => { setH(location.hash); scrollTo(0, 0) }; addEventListener('hashchange', f); return () => removeEventListener('hashchange', f) }, [])
  const [p = '', a = '', b = '', c = ''] = h.replace(/^#\/?/, '').split('/'), tab = OWNER[p] ?? p
  const page = p === '' ? <Today /> : p === 'learn' ? <Learn /> : p === 'practice' ? <Practice /> : p === 'exams' ? <Exams /> : p === 'progress' ? <Progress /> : p === 'mistakes' ? <Mistakes /> : p === 'lesson' ? <Lesson n={a} /> : p === 'skill' ? <Skill id={a} /> : p === 'session' ? <Session id={a} /> : p === 'briggs' ? (a ? <Briggs by={a} id={b} at={c} /> : <BriggsIndex />) : p === 'exam' ? <Exam id={a} /> : p === 'video' ? <Video v={a} t={+b || 0} /> : <Err e="This page does not exist." retry={() => { location.hash = '/' }} />
  return <><nav aria-label="Main"><b>MA261 Forge</b>{TABS.map(([k, t]) => <a key={k} href={'#/' + k} className={tab === k ? 'on' : ''} aria-current={tab === k ? 'page' : undefined}>{t}</a>)}<span className="sp" /><button className="link" onClick={() => { const t = dark ? 'light' : 'dark'; document.documentElement.dataset.theme = t; localStorage.theme = t; setDark(!dark) }}>{dark ? 'Light' : 'Dark'}</button></nav><main><Guard key={p + a + (p === 'briggs' ? b : '')}>{page}</Guard></main></>
}
createRoot(document.getElementById('root')!).render(<App />)
