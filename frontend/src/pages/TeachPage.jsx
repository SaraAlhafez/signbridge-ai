// TeachPage.jsx - "Teach the AI your signs".
// The learner records her own examples of a sign (landmark numbers only, no video is kept),
// then fine-tunes a personal copy of the model. The standard model is never changed, and the
// personal one is switched on only if it is better for her and not worse for other people.
// Backend: /api/personal/* and /api/stream/{sid}/finish with mode=teach (backend/personal.py).
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { LiveCapture, useSignCatalog, pct } from '../lib/signbridgeApi.js'
import './TeachPage.css'

const GOAL = 5                // recordings per sign we ask for
const RECORD_MS = 3000        // same 3 s window as the translator's "Translate a sign"
const WEAK_BELOW = 0.6        // Practice success rate under this -> marked as a sign to teach

function useTeachBackend() {
  // ?backend=http://127.0.0.1:8011 lets a test server be used without touching the real one
  const override = new URLSearchParams(window.location.search).get('backend')
  const [url, setUrl] = useState('')
  const [state, setState] = useState('checking')      // checking | ok | old | offline
  useEffect(() => {
    let cancelled = false
    const check = async () => {
      let sawOld = false
      for (const u of override ? [override] : ['http://localhost:8001', 'http://localhost:8000']) {
        try {
          const r = await fetch(`${u}/api/personal/status`, { signal: AbortSignal.timeout(3000) })
          if (r.ok) { if (!cancelled) { setUrl(u); setState('ok') } return }
          if (r.status === 404) sawOld = true
        } catch (e) {}
      }
      if (!cancelled) setState(sawOld ? 'old' : 'offline')
    }
    check()
    const t = setInterval(() => { if (state !== 'ok') check() }, 6000)
    return () => { cancelled = true; clearInterval(t) }
  }, [override, state])
  return { url, state }
}

export default function TeachPage() {
  const { url: backendUrl, state: backendState } = useTeachBackend()
  const { catalog } = useSignCatalog(backendUrl)
  const [status, setStatus] = useState(null)
  const [selected, setSelected] = useState('')
  const [filter, setFilter] = useState('')
  const [cameraOn, setCameraOn] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const [countdown, setCountdown] = useState(null)
  const [recording, setRecording] = useState(false)
  const [progress, setProgress] = useState(0)
  const [saving, setSaving] = useState(false)
  const [notice, setNotice] = useState(null)          // {kind: 'ok'|'warn', text}
  const [switching, setSwitching] = useState(false)
  const videoRef = useRef(null)
  const streamRef = useRef(null)
  // The <video> only appears once the AI is reachable, maybe after the camera started:
  // attach the stream whenever the element mounts.
  const setVideoEl = useCallback((el) => {
    videoRef.current = el
    if (el && streamRef.current && el.srcObject !== streamRef.current) {
      el.srcObject = streamRef.current
      el.play().catch(() => {})
    }
  }, [])

  const loadStatus = useCallback(async () => {
    if (!backendUrl) return
    try {
      const r = await fetch(`${backendUrl}/api/personal/status`)
      if (r.ok) setStatus(await r.json())
    } catch (e) {}
  }, [backendUrl])

  useEffect(() => { loadStatus() }, [loadStatus])

  // Poll while training runs
  const training = status?.training?.state === 'running'
  useEffect(() => {
    if (!training) return
    const t = setInterval(loadStatus, 1000)
    return () => clearInterval(t)
  }, [training, loadStatus])

  // Camera
  useEffect(() => {
    let cancelled = false
    navigator.mediaDevices?.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' }, audio: false })
      .then(async (stream) => {
        if (cancelled) { stream.getTracks().forEach((t) => t.stop()); return }
        streamRef.current = stream
        if (videoRef.current) { videoRef.current.srcObject = stream; await videoRef.current.play().catch(() => {}) }
        setCameraOn(true)
      })
      .catch(() => setCameraError('Camera access is needed to record your signs. Please allow it in the browser.'))
    return () => {
      cancelled = true
      streamRef.current?.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
  }, [])

  // Sign list: signs the AI gets wrong for you first, then the rest A-Z
  const weakBySign = useMemo(() => {
    const m = {}
    for (const w of status?.weak || []) m[w.sign] = w
    return m
  }, [status])
  const signs = useMemo(() => {
    const ids = catalog.filter((s) => s.fromBackend).map((s) => s.id)
    const rate = (id) => (weakBySign[id] ? weakBySign[id].correct / weakBySign[id].tries : 1)
    const isWeak = (id) => rate(id) < WEAK_BELOW
    return ids
      .filter((id) => id.toLowerCase().includes(filter.trim().toLowerCase()))
      .sort((a, b) => (isWeak(b) - isWeak(a))
        || (isWeak(a) ? (rate(a) - rate(b)) || (weakBySign[b].tries - weakBySign[a].tries) : a.localeCompare(b)))
      .map((id) => ({ id, weak: isWeak(id), info: weakBySign[id] }))
  }, [catalog, weakBySign, filter])

  useEffect(() => {
    if (!selected && status && signs.length) setSelected(signs[0].id)
  }, [signs, selected, status])

  const samples = status?.samples || {}
  const mine = samples[selected] || []
  const totalNew = Object.values(samples).reduce((n, ids) => n + ids.length, 0)
  const busy = countdown !== null || recording || saving

  const record = () => {
    if (!cameraOn || busy || !selected || training) return
    setNotice(null)
    let n = 2
    setCountdown(n)
    const tick = () => {
      n -= 1
      if (n > 0) { setCountdown(n); setTimeout(tick, 800) } else { setCountdown(null); capture() }
    }
    setTimeout(tick, 800)
  }

  const capture = async () => {
    const sign = selected
    const live = new LiveCapture(backendUrl, videoRef.current)
    try {
      await live.start()
    } catch (e) {
      setNotice({ kind: 'warn', text: "Couldn't reach the AI. Is the AI server running?" })
      return
    }
    setRecording(true)
    const t0 = Date.now()
    await new Promise((resolve) => {
      const iv = setInterval(() => {
        const e = Date.now() - t0
        setProgress(Math.min(100, Math.round((e / RECORD_MS) * 100)))
        if (e >= RECORD_MS) { clearInterval(iv); resolve() }
      }, 40)
    })
    setRecording(false)
    setProgress(0)
    setSaving(true)
    try {
      const res = await live.finish({ mode: 'teach', target_sign: sign })
      if (res.status === 'saved') setNotice({ kind: 'ok', text: `Saved your ${sign}.` })
      else setNotice({ kind: 'warn', text: res.message || "That recording couldn't be used. Please try again." })
    } catch (e) {
      setNotice({ kind: 'warn', text: "That recording didn't reach the AI. Please try again." })
    }
    setSaving(false)
    loadStatus()
  }

  const remove = async (id) => {
    await fetch(`${backendUrl}/api/personal/sample/${encodeURIComponent(id)}`, { method: 'DELETE' }).catch(() => {})
    loadStatus()
  }

  const train = async () => {
    setNotice(null)
    try {
      const r = await fetch(`${backendUrl}/api/personal/train`, { method: 'POST' })
      const d = await r.json()
      if (!r.ok) setNotice({ kind: 'warn', text: d.detail || 'Training could not start.' })
      else if (!d.started) setNotice({ kind: 'warn', text: d.message })
    } catch (e) {
      setNotice({ kind: 'warn', text: "Couldn't reach the AI. Is the AI server running?" })
    }
    loadStatus()
  }

  const useModel = async (use) => {
    setSwitching(true)
    try {
      const form = new FormData()
      form.append('use', use ? 'true' : 'false')
      const r = await fetch(`${backendUrl}/api/personal/use`, { method: 'POST', body: form })
      if (r.ok) setStatus(await r.json())
    } catch (e) {}
    setSwitching(false)
  }

  if (backendState !== 'ok') {
    return (
      <main className="teach-page page-wrapper">
        <div className="container">
          <h1>Teach the AI your signs</h1>
          <div className="teach-card teach-blocked">
            {backendState === 'checking' && 'Connecting to the AI…'}
            {backendState === 'offline' && 'The AI server is not running. Start it, then reload this page.'}
            {backendState === 'old' && 'The AI server is running an older version. Close it and start it again, then reload this page.'}
          </div>
        </div>
      </main>
    )
  }

  const tr = status?.training || {}
  const report = tr.report || status?.report
  const info = weakBySign[selected]

  return (
    <main className="teach-page page-wrapper">
      <div className="container">
        <header className="teach-header">
          <div>
            <h1>Teach the AI your signs</h1>
            <p>Record a sign a few times the way <em>you</em> sign it. The AI then learns your way of signing.</p>
          </div>
          <div className="teach-switch" role="group" aria-label="Which AI to use">
            <button type="button" className={status?.using_personal ? 'is-on' : ''}
              disabled={!status?.personal_available || switching || training}
              title={status?.personal_available ? '' : 'Teach the AI first'}
              onClick={() => useModel(true)}>My model</button>
            <button type="button" className={!status?.using_personal ? 'is-on' : ''}
              disabled={switching || training} onClick={() => useModel(false)}>Standard model</button>
          </div>
        </header>

        <div className="teach-layout">
          <aside className="teach-card teach-list" aria-label="Signs">
            <input className="teach-filter" placeholder="Find a sign…" value={filter}
              onChange={(e) => setFilter(e.target.value)} aria-label="Find a sign" />
            <ul>
              {signs.map((s) => {
                const n = (samples[s.id] || []).length
                return (
                  <li key={s.id}>
                    <button type="button" className={`teach-sign ${s.id === selected ? 'is-selected' : ''}`}
                      onClick={() => { setSelected(s.id); setNotice(null) }}>
                      <span className="teach-sign-name">{s.weak && <span aria-label="often not recognised">⚠️ </span>}{s.id}</span>
                      <span className={`teach-count ${n >= GOAL ? 'is-full' : ''}`}>{n > 0 ? `${Math.min(n, GOAL)}/${GOAL}` : ''}{n >= GOAL ? ' ✓' : ''}</span>
                    </button>
                  </li>
                )
              })}
            </ul>
          </aside>

          <section className="teach-card teach-record" aria-label={`Record ${selected}`}>
            <h2>{selected}</h2>
            {info && (
              <p className="teach-hint">
                In your practice the AI recognised this {info.correct} of {info.tries} times.
              </p>
            )}
            <div className="teach-videos">
              <figure>
                {selected && (
                  <video key={selected} className="teach-ref" src={`${backendUrl}/api/reference_video/${encodeURIComponent(selected)}`}
                    autoPlay loop muted playsInline />
                )}
                <figcaption>How it is signed</figcaption>
              </figure>
              <figure className="teach-cam-wrap">
                <video ref={setVideoEl} className="teach-cam" autoPlay muted playsInline />
                {(countdown !== null || recording) && (
                  <div className="teach-overlay" aria-live="assertive">
                    {countdown !== null ? countdown : 'Sign now!'}
                  </div>
                )}
                {recording && <div className="teach-bar"><span style={{ width: `${progress}%` }} /></div>}
                <figcaption>You</figcaption>
              </figure>
            </div>
            {cameraError && <p className="teach-notice is-warn">{cameraError}</p>}
            <p className="teach-steps">Start with your hands down. After “Sign now!”, make the sign once, then lower your hands.</p>
            <button type="button" className="teach-btn is-primary" onClick={record}
              disabled={!cameraOn || busy || training || !selected}>
              {countdown !== null ? `Get ready… ${countdown}` : recording ? 'Recording…' : saving ? 'Saving…' : `Record ${selected}`}
            </button>
            {notice && <p className={`teach-notice is-${notice.kind}`} role="status">{notice.text}</p>}

            <div className="teach-mine">
              <h3>Your recordings of {selected} ({mine.length}/{GOAL})</h3>
              {mine.length === 0 ? <p className="teach-muted">None yet.</p> : (
                <ul>
                  {mine.map((id, i) => (
                    <li key={id}>
                      <span>✓ Recording {i + 1}</span>
                      <button type="button" className="teach-del" onClick={() => remove(id)}
                        aria-label={`Delete recording ${i + 1}`} disabled={training}>✕</button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </section>
        </div>

        <section className="teach-card teach-train" aria-label="Teach the AI">
          <div className="teach-train-text">
            <h2>Teach the AI</h2>
            <p>
              The AI will learn from your {totalNew} new recording{totalNew === 1 ? '' : 's'}
              {status?.old_attempts ? ` and ${status.old_attempts} recordings from your practice` : ''}.
              This takes a few minutes. The standard model is kept, so you can always switch back.
            </p>
          </div>
          <button type="button" className="teach-btn is-primary" onClick={train} disabled={training || busy}>
            {training ? 'Learning…' : 'Teach the AI'}
          </button>
          {training && (
            <div className="teach-progress" role="progressbar" aria-valuenow={Math.round((tr.progress || 0) * 100)}
              aria-valuemin={0} aria-valuemax={100}>
              <div className="teach-bar is-big"><span style={{ width: `${Math.round((tr.progress || 0) * 100)}%` }} /></div>
              <p className="teach-muted">{tr.message}</p>
            </div>
          )}
          {!training && tr.state === 'error' && <p className="teach-notice is-warn">{tr.message}</p>}
          {!training && report && (
            <div className={`teach-result ${report.accepted ? 'is-good' : 'is-kept'}`}>
              <p className="teach-result-title">{report.accepted ? 'Your model is ready and switched on.' : 'The standard model was kept.'}</p>
              <p>Your signs: <strong>{pct(report.before_user)} → {pct(report.after_user)}</strong> recognised</p>
              <p>Other people's signs: {pct(report.before_dataset)} → {pct(report.after_dataset)}</p>
              {!report.accepted && <p>{report.message}</p>}
              <p className="teach-muted">Measured on your {report.checked_on} newest recordings, kept aside while the AI practised.</p>
            </div>
          )}
        </section>
      </div>
    </main>
  )
}
