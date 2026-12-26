import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { M } from './ui'
// Mathematical axes are used throughout: z points up. The camera's up vector is set to match.
type Srf = { f: (u: number, v: number) => [number, number, number]; c?: string; o?: number }
type Line = { p: [number, number, number][]; c: string }
type Vec = { a: [number, number, number]; d: [number, number, number]; c: string }
const css = (v: string) => getComputedStyle(document.documentElement).getPropertyValue(v).trim()
function Scene({ s, l, a, label }: { s: Srf[]; l?: Line[]; a?: Vec[]; label: string }) {
  const box = useRef<HTMLDivElement>(null), st = useRef<any>(null), [bad, setBad] = useState(false)
  useEffect(() => {
    const el = box.current!; let r: THREE.WebGLRenderer
    try { r = new THREE.WebGLRenderer({ antialias: true, alpha: true }) } catch { setBad(true); return }
    const w = el.clientWidth || 500, h = 340, sc = new THREE.Scene(), cam = new THREE.PerspectiveCamera(38, w / h, .1, 100); cam.up.set(0, 0, 1); cam.position.set(7.4, 5.3, 4.6)
    r.setPixelRatio(Math.min(2, devicePixelRatio)); r.setSize(w, h); el.appendChild(r.domElement); sc.add(new THREE.AmbientLight(0xffffff, 1.6)); const d = new THREE.DirectionalLight(0xffffff, 2); d.position.set(3, 2, 6); sc.add(d)
    const mid = css('--soft')
    for (const [n, v] of [['x', [1, 0, 0]], ['y', [0, 1, 0]], ['z', [0, 0, 1]]] as [string, number[]][]) { sc.add(new THREE.ArrowHelper(new THREE.Vector3(...v), new THREE.Vector3(), 2.7, mid, .16, .09)); const c = document.createElement('canvas'); c.width = c.height = 64; const x = c.getContext('2d')!; x.font = '44px serif'; x.fillStyle = mid; x.fillText(n, 18, 44); const t = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c) })); t.position.set(v[0] * 2.95, v[1] * 2.95, v[2] * 2.95); t.scale.setScalar(.42); sc.add(t) }
    const g = new THREE.Group(); sc.add(g); const ctl = new OrbitControls(cam, r.domElement); ctl.enableZoom = false; ctl.enablePan = false; const draw = () => r.render(sc, cam); ctl.addEventListener('change', draw); st.current = { g, draw }
    const ro = new ResizeObserver(() => { const n = el.clientWidth; if (n) { r.setSize(n, h); cam.aspect = n / h; cam.updateProjectionMatrix(); draw() } }); ro.observe(el)
    return () => { ro.disconnect(); ctl.dispose(); r.dispose(); r.domElement.remove(); st.current = null }
  }, [])
  useEffect(() => {
    if (!st.current) return; const { g, draw } = st.current as { g: THREE.Group; draw: () => void }; g.children.slice().forEach((c: any) => { c.geometry?.dispose(); c.material?.dispose?.(); g.remove(c) })
    for (const { f, c = '--acc', o = .72 } of s) { const N = 48, P: number[] = [], I: number[] = []; for (let i = 0; i <= N; i++) for (let j = 0; j <= N; j++) P.push(...f(i / N, j / N)); for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { const k = i * (N + 1) + j; I.push(k, k + N + 1, k + 1, k + 1, k + N + 1, k + N + 2) } const b = new THREE.BufferGeometry(); b.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); b.setIndex(I); b.computeVertexNormals(); g.add(new THREE.Mesh(b, new THREE.MeshLambertMaterial({ color: css(c), side: THREE.DoubleSide, transparent: true, opacity: o, depthWrite: o > .6 }))) }
    for (const { p, c } of l || []) g.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(p.map(q => new THREE.Vector3(...q))), 90, .035, 6), new THREE.MeshBasicMaterial({ color: css(c) })))
    for (const { a: q, d, c } of a || []) { const v = new THREE.Vector3(...d), n = v.length(); if (n > .02) g.add(new THREE.ArrowHelper(v.normalize(), new THREE.Vector3(...q), n, css(c), Math.min(.2, n * .4), Math.min(.12, n * .25))) }
    draw()
  })
  return bad ? <p className="soft">3D needs WebGL, which this browser does not offer.</p> : <div ref={box} role="img" aria-label={label} style={{ height: 340, touchAction: 'pan-y' }} />
}
const T = 2 * Math.PI, S = ({ l, v, set, a, b, s = .05 }: { l: string; v: number; set: (n: number) => void; a: number; b: number; s?: number }) => <label className="small"><M>{l}</M> <span className="num">{v.toFixed(2)}</span><input type="range" min={a} max={b} step={s} value={v} onChange={e => set(+e.target.value)} /></label>
function Quadric() {
  const [k, sk] = useState(1), [z, sz] = useState(1), H = 2.1, r2 = z * z + k, name = k > .02 ? 'hyperboloid of one sheet' : k < -.02 ? 'hyperboloid of two sheets' : 'double cone'
  const m = k < 0 ? Math.sqrt(-k) : 0, at = (sg: number, lo: number, hi: number): Srf => ({ f: (u, v) => { const h = lo + (hi - lo) * u, r = Math.sqrt(Math.max(0, h * h + k)); return [r * Math.cos(T * v), r * Math.sin(T * v), sg * h] } })
  const ring = r2 > .001 ? [{ c: '--bad', p: Array.from({ length: 61 }, (_, i) => [Math.sqrt(r2) * Math.cos(T * i / 60), Math.sqrt(r2) * Math.sin(T * i / 60), z] as [number, number, number]) }] : []
  return <><Scene label="Quadric surface and one horizontal trace" s={[at(1, m, H), at(-1, m, H)]} l={ring} /><p className="small"><M>{`$x^2+y^2-z^2=${k.toFixed(2)}$ is a **${name}**. In the plane $z=${z.toFixed(2)}$ the trace is $x^2+y^2=${r2.toFixed(2)}$: ${r2 > .001 ? `a circle of radius $${Math.sqrt(r2).toFixed(2)}$` : Math.abs(r2) <= .001 ? 'one point' : 'empty'}.`}</M></p><S l="Right-hand side $k$" v={k} set={sk} a={-1.5} b={1.5} /><S l="Slice at $z$" v={z} set={sz} a={-2} b={2} /></>
}
function Tangent() {
  const [x, sx] = useState(.6), [y, sy] = useState(-.5), f = (a: number, b: number) => 2 - .35 * a * a - .35 * b * b, z = f(x, y), fx = -.7 * x, fy = -.7 * y, n = Math.hypot(fx, fy, 1)
  return <><Scene label="Paraboloid with tangent plane and normal" s={[{ f: (u, v) => { const r = 2.1 * u; return [r * Math.cos(T * v), r * Math.sin(T * v), f(r * Math.cos(T * v), r * Math.sin(T * v))] } }, { c: '--warn', o: .5, f: (u, v) => { const a = 1.8 * u - .9, b = 1.8 * v - .9; return [x + a, y + b, z + fx * a + fy * b] } }]} a={[{ a: [x, y, z], d: [-fx / n, -fy / n, 1 / n], c: '--bad' }]} />
    <p className="small"><M>{`$z=2-0.35(x^2+y^2)$ at $(${x.toFixed(2)},${y.toFixed(2)},${z.toFixed(2)})$. Tangent plane: $z=${z.toFixed(2)}${fx < 0 ? '' : '+'}${fx.toFixed(2)}(x-x_0)${fy < 0 ? '' : '+'}${fy.toFixed(2)}(y-y_0)$. The red normal is parallel to $\\langle -f_x,-f_y,1\\rangle$.`}</M></p><S l="$x_0$" v={x} set={sx} a={-1.3} b={1.3} /><S l="$y_0$" v={y} set={sy} a={-1.3} b={1.3} /></>
}
function Sph() {
  const [p, sp] = useState(.8), [t, st] = useState(4.2), R = 2, at = (r: number, a: number, b: number): [number, number, number] => [r * Math.sin(a) * Math.cos(b), r * Math.sin(a) * Math.sin(b), r * Math.cos(a)]
  return <><Scene label="Region in spherical coordinates" s={[{ f: (u, v) => at(R, p * u, t * v) }, { c: '--warn', o: .55, f: (u, v) => at(R * u, p, t * v) }]} a={[{ a: [0, 0, 0], d: at(R, p, 0), c: '--bad' }]} /><p className="small"><M>{`$0\\le\\rho\\le 2$, $0\\le\\varphi\\le ${p.toFixed(2)}$, $0\\le\\theta\\le ${t.toFixed(2)}$. The angle $\\varphi$ opens from the positive $z$-axis. Volume $=\\int\\!\\!\\int\\!\\!\\int\\rho^2\\sin\\varphi\\,d\\rho\\,d\\varphi\\,d\\theta=\\tfrac{8}{3}(1-\\cos\\varphi_0)\\,\\theta_0=${(8 / 3 * (1 - Math.cos(p)) * t).toFixed(2)}$.`}</M></p><S l="$\varphi_0$" v={p} set={sp} a={.1} b={3.14} /><S l="$\theta_0$" v={t} set={st} a={.2} b={6.28} /></>
}
function Stokes() {
  const [h, sh] = useState(1.6), [up, su] = useState(true), sg = up ? 1 : -1, R = 1.6
  const rim = Array.from({ length: 61 }, (_, i) => [R * Math.cos(T * i / 60), R * Math.sin(T * i / 60), 0] as [number, number, number]), ar: Vec[] = Array.from({ length: 6 }, (_, i) => { const a = T * i / 6; return { a: [R * Math.cos(a), R * Math.sin(a), 0], d: [-sg * .6 * Math.sin(a), sg * .6 * Math.cos(a), 0], c: '--bad' } })
  const nr: Vec[] = [[0, 0], [.8, 0], [.8, T / 3], [.8, 2 * T / 3]].map(([r, a]) => { const x = r * Math.cos(a), y = r * Math.sin(a), z = h * (1 - r * r / R / R), m = 2 * h / R / R, n = Math.hypot(m * x, m * y, 1); return { a: [x, y, z], d: [sg * .7 * m * x / n, sg * .7 * m * y / n, sg * .7 / n], c: '--ink' } })
  return <><Scene label="Surface with oriented boundary" s={[{ f: (u, v) => { const r = R * u; return [r * Math.cos(T * v), r * Math.sin(T * v), h * (1 - u * u)] } }]} l={[{ p: rim, c: '--bad' }]} a={[...ar, ...nr]} /><p className="small"><M>{`For $\\mathbf F=\\langle -y,x,0\\rangle$, $\\nabla\\times\\mathbf F=\\langle 0,0,2\\rangle$. Circulation along the red boundary $=${(sg * 2 * Math.PI * R * R).toFixed(2)}$, and the flux of the curl through the surface is the same **for every height**. Reversing the normal reverses the boundary direction and the sign.`}</M></p><S l="Height of the surface" v={h} set={sh} a={-1.8} b={2.2} /><button className="btn small" onClick={() => su(!up)}>Reverse the orientation</button></>
}
export default function Viz3({ kind }: { kind: string }) { return kind === 'quadric' ? <Quadric /> : kind === 'tangent' ? <Tangent /> : kind === 'sph' ? <Sph /> : <Stokes /> }
