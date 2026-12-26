import katex from 'katex'
import 'katex/dist/katex.min.css'
import { Fragment, ReactNode, useMemo } from 'react'
const isRow = (l: string) => /^\s*\|.*\|\s*$/.test(l)
const cells = (l: string) => (l.trim().slice(1, -1).match(/(?:\$[^$]*\$|[^|$])+/g) || []).map(c => c.trim())
/** Text with $math$, **bold** and, in blocks, simple pipe tables. */
export function M({ children, block }: { children: string; block?: boolean }) {
  if (!block || !children.split('\n').some(isRow)) return <Txt block={block}>{children}</Txt>
  const out: ReactNode[] = [], L = children.split('\n')
  for (let i = 0; i < L.length;) { let j = i; const t = isRow(L[i]); while (j < L.length && isRow(L[j]) === t) j++; const g = L.slice(i, j)
    if (!t) { const x = g.join('\n').trim(); if (x) out.push(<Txt key={i} block>{x}</Txt>) }
    else { const r = g.filter(l => !/^[\s|:-]+$/.test(l)).map(cells), h = g.length > 1 && /^[\s|:-]+$/.test(g[1]); out.push(<div key={i} className="tbl"><table>{h && <thead><tr>{r[0].map((c, k) => <th key={k}><Txt>{c}</Txt></th>)}</tr></thead>}<tbody>{r.slice(h ? 1 : 0).map((q, k) => <tr key={k}>{q.map((c, m) => <td key={m}><Txt>{c}</Txt></td>)}</tr>)}</tbody></table></div>) }
    i = j }
  return <>{out}</>
}
function Txt({ children, block }: { children: string; block?: boolean }) {
  const parts = useMemo(() => children.split(/(\$\$[^$]+\$\$|\$[^$]+\$)/).map(p => {
    if (!p.startsWith('$')) return { t: p }
    const d = p.startsWith('$$'); return { h: katex.renderToString(p.replace(/^\$+|\$+$/g, ''), { displayMode: d, throwOnError: false, strict: false }) }
  }), [children])
  const out = parts.map((p, i) => p.h ? <span key={i} dangerouslySetInnerHTML={{ __html: p.h }} /> : <Fragment key={i}>{p.t!.split(/(\*\*[^*]+\*\*|\n)/).map((s, j) => s === '\n' ? <br key={j} /> : s.startsWith('**') ? <b key={j}>{s.slice(2, -2)}</b> : s)}</Fragment>)
  return block ? <p className="math">{out}</p> : <span className="math">{out}</span>
}
export const Bar = ({ v, label }: { v: number; label: string }) => <div className="bar" role="progressbar" aria-label={label} aria-valuenow={Math.round(v * 100)} aria-valuemin={0} aria-valuemax={100}><i style={{ width: `${Math.max(0, Math.min(1, v)) * 100}%` }} /></div>
export const Err = ({ e, retry }: { e: string; retry?: () => void }) => <div className="notice bad" role="alert">{e}{retry && <button className="link" onClick={retry}>Try again</button>}</div>
export const Wait = () => <div className="wait" role="status">Loading</div>
export const Head = ({ t, children }: { t: string; children?: ReactNode }) => <header className="head"><h1>{t}</h1>{children && <p>{children}</p>}</header>
export const Tag = ({ s, children }: { s: string; children: ReactNode }) => <span className={'tag ' + s}>{children}</span>
