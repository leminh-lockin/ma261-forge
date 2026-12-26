// Renders every formula of the question bank and published papers with KaTeX, exactly as the app does. Prints failures.
import { createRequire } from 'node:module'; import { execFileSync } from 'node:child_process'
const katex = createRequire(new URL('../frontend/package.json', import.meta.url))('katex')
const py = `import json,sqlite3,os
o=[]
for i,s,op,so,idea,h in sqlite3.connect('content/bank.db').execute('select id,stem,options,solution,idea,hints from items'):
  o.append([i,[s,idea or '']+[x for k in json.loads(op) for x in (k['t'],k.get('why') or '')]+json.loads(so)+json.loads(h)])
if os.path.exists('content/papers.json'):
  o+=[[q['id'],q['steps']] for p in json.load(open('content/papers.json')) for q in p['questions']]
o+=[[s['id'],[s['explain'],s['trap'],s['relation'] or '']] for s in json.load(open('content/skills.json'))['skills']]
print(json.dumps(o))`
const rows = JSON.parse(execFileSync('.venv/bin/python', ['-c', py], { maxBuffer: 1 << 29 })), bad = [], seen = new Set(); let n = 0
for (const [id, ts] of rows) for (const t of ts) {
  if (typeof t !== 'string' || seen.has(t)) continue; seen.add(t)
  for (const p of t.split(/(\$\$[^$]+\$\$|\$[^$]+\$)/)) {
    if (!p.startsWith('$') || p.length < 3) { if (/\$|\\(frac|int|mathbf|langle|sqrt|pi|theta)/.test(p)) bad.push([id, 'math outside $', p.slice(0, 90)]); continue }
    n++; const m = p.replace(/^\$+|\$+$/g, '')
    try { katex.renderToString(m, { displayMode: p.startsWith('$$'), throwOnError: true, strict: false }) } catch (e) { bad.push([id, e.message.slice(0, 90), m.slice(0, 90)]) }
    if (/[-+]\s*[-+](?!\s*\\)|\b(nan|zoo|oo)\b/.test(m.replace(/\\[a-zA-Z]+/g, '§')) && !/[\^_]\{?[-+]/.test(m)) bad.push([id, 'doubled sign', m.slice(0, 90)])
  }
}
console.log(`${n} formulas, ${bad.length} problems`); const f = {}; for (const b of bad) (f[b[0].split(':')[0] + ' ' + b[1]] ||= []).push(b); for (const k in f) console.log(k, f[k].length, f[k][0][2]); process.exit(bad.length ? 1 : 0)
