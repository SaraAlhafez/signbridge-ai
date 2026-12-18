// signbridgeApi.js - shared helpers for the sign catalog and continuous (sentence) recognition.
// The sign list always comes from the backend model that is actually loaded, so the
// interface never offers a sign the model cannot recognise.
import { useEffect, useRef, useState, useCallback } from 'react'
import { SIGNS as LOCAL_SIGNS, CATEGORY_COLORS } from './signs25.js'

export const MAX_SENTENCE_SECONDS = 20
const LIVE_MIN_FPS = 8   // below this, fall back to uploading the normal recording

const LOCAL_BY_ID = Object.fromEntries(LOCAL_SIGNS.map((s) => [s.id, s]))

// Sign catalog from /api/sign_catalog; falls back to the built-in 25 signs if the
// backend is not reachable yet.
export function useSignCatalog(backendUrl) {
  const [catalog, setCatalog] = useState(() =>
    LOCAL_SIGNS.map((s) => ({ ...s, hasWrittenGuide: true, fromBackend: false }))
  )
  const [modelDir, setModelDir] = useState('')
  const [offline, setOffline] = useState(false)
  const [demoSigns, setDemoSigns] = useState([])     // high-accuracy Translation vocabulary

  useEffect(() => {
    if (!backendUrl) return
    let cancelled = false
    let retryTimer = null
    // Keep asking until the backend answers, so a page opened while the AI service was
    // still starting (or restarting) switches from the built-in 25 signs to the real list.
    const load = () => fetch(`${backendUrl}/api/sign_catalog`, { signal: AbortSignal.timeout(4000) })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((data) => {
        if (cancelled || !Array.isArray(data.signs) || data.signs.length === 0) return
        setOffline(false)
        setModelDir(data.model_dir || '')
        setDemoSigns(Array.isArray(data.demo_signs) ? data.demo_signs : [])
        setCatalog(
          data.signs.map((s) => ({
            ...(LOCAL_BY_ID[s.id] || {}),
            id: s.id,
            category: LOCAL_BY_ID[s.id]?.category || s.category,
            color: LOCAL_BY_ID[s.id]?.color || CATEGORY_COLORS[s.category] || CATEGORY_COLORS.Other,
            desc: LOCAL_BY_ID[s.id]?.desc || '',
            hasWrittenGuide: !!s.has_written_guide,
            referenceClips: s.reference_clips || 0,
            reliability: s.reliability || null,
            fromBackend: true,
          }))
        )
      })
      .catch(() => {
        if (cancelled) return
        setOffline(true)
        retryTimer = setTimeout(load, 5000)
      })
    load()
    return () => { cancelled = true; if (retryTimer) clearTimeout(retryTimer) }
  }, [backendUrl])

  // offline = true while the AI service cannot be reached and the built-in 25 signs are shown
  return { catalog, modelDir, offline, demoSigns }
}

// Record a longer clip (several signs with short pauses) and send it to /api/predict_sequence.
// start({ target, onResult }) begins recording; stop() (or the 20 s limit) ends it and the
// backend result is delivered to onResult (null on failure).
export function useSentenceRecorder({ streamRef, backendUrl, videoRef = null }) {
  const [state, setState] = useState('idle')   // idle | recording | analysing
  const [elapsed, setElapsed] = useState(0)
  const [error, setError] = useState('')
  const recorderRef = useRef(null)
  const chunksRef = useRef([])
  const startedRef = useRef(0)
  const timerRef = useRef(null)
  const jobRef = useRef({ target: null, onResult: null })

  const clearTimer = () => {
    if (timerRef.current) clearInterval(timerRef.current)
    timerRef.current = null
  }

  const stop = useCallback(() => {
    const recorder = recorderRef.current
    if (!recorder || recorder.state !== 'recording') return
    clearTimer()
    const durationMs = Date.now() - startedRef.current
    const { target, onResult, live } = jobRef.current
    if (live) live.stopCapture()
    recorder.onstop = async () => {
      setState('analysing')
      let result = null
      // Live path first: frames were already analysed while signing.
      if (live && await live.ready) {
        try {
          result = await live.finish({ mode: 'sentence', target_sentence: (target || []).join(',') })
        } catch (e) {
          result = null
        }
      }
      if (result) {
        setState('idle')
        onResult && onResult(result)
        return
      }
      // Fallback: upload the whole recording and analyse it afterwards.
      try {
        const blob = new Blob(chunksRef.current, { type: 'video/webm' })
        const form = new FormData()
        form.append('video', blob, 'sentence.webm')
        form.append('duration_ms', String(durationMs))
        if (Array.isArray(target) && target.length) form.append('target_sentence', target.join(','))
        const resp = await fetch(`${backendUrl}/api/predict_sequence`, {
          method: 'POST',
          body: form,
          signal: AbortSignal.timeout(120000),
        })
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`)
        result = await resp.json()
      } catch (e) {
        setError("The AI didn't answer in time. Check that the AI service is running, then try again.")
      } finally {
        setState('idle')
        onResult && onResult(result)
      }
    }
    recorder.stop()
  }, [backendUrl])

  const start = useCallback(({ target = null, onResult = null } = {}) => {
    setError('')
    if (!streamRef.current) {
      setError('Start the camera first.')
      return false
    }
    let recorder = null
    for (const mime of ['video/webm;codecs=vp8', 'video/webm', 'video/mp4', '']) {
      try {
        if (mime && !MediaRecorder.isTypeSupported(mime)) continue
        recorder = new MediaRecorder(streamRef.current, mime ? { mimeType: mime } : {})
        break
      } catch (e) {}
    }
    if (!recorder) {
      setError("Your browser couldn't record from the camera. Reload the page and allow camera access.")
      return false
    }
    let live = null
    if (videoRef?.current) {
      live = new LiveCapture(backendUrl, videoRef.current)
      live.ready = live.start().then(() => true).catch(() => false)
    }
    jobRef.current = { target, onResult, live }
    chunksRef.current = []
    recorder.ondataavailable = (e) => { if (e.data && e.data.size > 0) chunksRef.current.push(e.data) }
    recorderRef.current = recorder
    recorder.start(200)
    startedRef.current = Date.now()
    setElapsed(0)
    setState('recording')
    timerRef.current = setInterval(() => {
      const s = (Date.now() - startedRef.current) / 1000
      setElapsed(s)
      if (s >= MAX_SENTENCE_SECONDS) stopRef.current()
    }, 200)
    return true
  }, [streamRef, backendUrl, videoRef])

  // keep the latest stop() reachable from the timer
  const stopRef = useRef(stop)
  useEffect(() => { stopRef.current = stop }, [stop])

  const cancel = useCallback(() => {
    clearTimer()
    jobRef.current.live?.cancel()
    const recorder = recorderRef.current
    if (recorder && recorder.state === 'recording') {
      recorder.onstop = null
      recorder.stop()
    }
    setState('idle')
  }, [])

  useEffect(() => () => {
    clearTimer()
    try {
      if (recorderRef.current?.state === 'recording') {
        recorderRef.current.onstop = null
        recorderRef.current.stop()
      }
    } catch (e) {}
  }, [])

  return { state, elapsed, error, start, stop, cancel }
}

// LiveCapture: sends camera frames to the backend WHILE the learner signs (~15 per second,
// the rate the training data used), so the hand tracking is already done when recording
// stops and the result arrives almost at once (measured: 0.04 s instead of 2 s).
// Usage: const live = new LiveCapture(url, videoEl); await live.start(); ...; await live.finish(fields)
export class LiveCapture {
  // opts.live: continuous translation - the backend finds each finished sign in the stream
  //            and returns it with the frames response; opts.onResponse receives those.
  constructor(backendUrl, videoEl, fps = 15, opts = {}) {
    this.url = backendUrl
    this.video = videoEl
    this.fps = fps
    this.live = !!opts.live
    this.onResponse = opts.onResponse || null
    this.onError = opts.onError || null
    this.vocab = opts.vocab || ''          // 'demo' = only the most reliable signs
    this.sid = null
    this.timer = null
    this.queue = []
    this.chain = Promise.resolve()
    this.pendingBlobs = 0
    this.count = 0
    this.failed = false
    this.canvas = document.createElement('canvas')
  }

  async start() {
    const q = this.live ? `?live=true&fps=${this.fps}${this.vocab ? `&vocab=${this.vocab}` : ''}` : ''
    const r = await fetch(`${this.url}/api/stream/start${q}`, { method: 'POST', signal: AbortSignal.timeout(this.live ? 15000 : 5000) })
    if (!r.ok) throw new Error(`HTTP ${r.status}`)
    this.sid = (await r.json()).session
    this.startedAt = performance.now()
    this.timer = setInterval(() => this._grab(), 1000 / this.fps)
    // Short recordings pause the on-screen skeleton; continuous translation only slows it.
    if (this.live) LiveCapture.slow += 1
    else LiveCapture.active += 1
    this._counted = true
    this._grab()
  }

  _grab() {
    const v = this.video
    if (!v || v.readyState < 2 || !v.videoWidth) return
    // Continuous translation: never queue frames faster than the AI can track them. When it
    // falls behind, skip frames (the backend is told the real rate) instead of building up a
    // backlog that made the words arrive later and later.
    // One frame at a time: the picture the AI works on is never more than one frame old
    // (measured on this laptop on battery: 250-650 ms per frame, so a queue meant seconds of lag).
    if (this.live && (this.inFlight || 0) + this.pendingBlobs >= 1) return
    const c = this.canvas
    if (c.width !== v.videoWidth || c.height !== v.videoHeight) {
      c.width = v.videoWidth
      c.height = v.videoHeight
    }
    // Draw the raw camera frame (the on-screen mirror is CSS only, so this is unmirrored,
    // like the recordings the model was trained on).
    c.getContext('2d').drawImage(v, 0, 0, c.width, c.height)
    this.pendingBlobs += 1
    c.toBlob((blob) => {
      this.pendingBlobs -= 1
      if (!blob) return
      this.queue.push(blob)
      this.count += 1
      if (this.queue.length >= (this.live ? 1 : 3)) this._send(this.queue.splice(0, this.queue.length))
    }, 'image/jpeg', 0.85)
  }

  _send(blobs) {
    const form = new FormData()
    blobs.forEach((b, i) => form.append('frames', b, `f${i}.jpg`))
    // Continuous translation: tell the backend the rate frames are REALLY captured at (a busy
    // laptop captures fewer than asked), so its pause and hold timing stays right.
    if (this.live) {
      const secs = (performance.now() - (this.startedAt || performance.now())) / 1000
      if (secs > 1.5) form.append('fps', String(this.count / secs))
    }
    // One request at a time, in order, so frames are tracked in the order they were taken
    this.inFlight = (this.inFlight || 0) + 1
    const done = () => { this.inFlight -= 1 }
    this.chain = this.chain.then(() =>
      fetch(`${this.url}/api/stream/${this.sid}/frames`, { method: 'POST', body: form, signal: AbortSignal.timeout(15000) })
        .then(async (r) => {
          if (!r.ok) {
            this.failed = true
            // e.g. the AI service restarted and forgot this session: let the page reconnect
            if (this.onError && !this._errored) { this._errored = true; this.onError(r.status) }
            return
          }
          if (this.onResponse) {
            try { this.onResponse(await r.json()) } catch (e) {}
          }
        })
        .catch(() => { this.failed = true })
        .finally(done)
    )
  }

  stopCapture() {
    if (this.timer) clearInterval(this.timer)
    this.timer = null
    if (this._counted) {
      if (this.live) LiveCapture.slow -= 1
      else LiveCapture.active -= 1
      this._counted = false
    }
    this.elapsed = (performance.now() - (this.startedAt || performance.now())) / 1000
  }

  async finish(fields = {}) {
    this.stopCapture()
    for (let i = 0; i < 20 && this.pendingBlobs > 0; i++) await new Promise((r) => setTimeout(r, 25))
    if (this.queue.length) this._send(this.queue.splice(0, this.queue.length))
    await this.chain
    if (this.failed) throw new Error('Some frames could not be sent')
    // If the browser slowed this page's timers (tab in the background, busy laptop), too few
    // frames were captured; the caller then uses the normal recording, which is not affected.
    const capturedFps = this.elapsed > 0 ? this.count / this.elapsed : this.fps
    if (!this.live && capturedFps < LIVE_MIN_FPS) throw new Error(`Only ${capturedFps.toFixed(1)} frames per second captured`)
    const form = new FormData()
    form.append('fps', String(capturedFps))
    Object.entries(fields).forEach(([k, v]) => { if (v !== undefined && v !== null && v !== '') form.append(k, v) })
    const r = await fetch(`${this.url}/api/stream/${this.sid}/finish`, { method: 'POST', body: form, signal: AbortSignal.timeout(30000) })
    if (!r.ok) throw new Error(`HTTP ${r.status}`)
    return r.json()
  }

  cancel() {
    this.stopCapture()
    this.queue = []
  }
}

// Number of live captures running. Pages pause their on-screen hand-skeleton tracker while
// this is > 0, so the laptop's CPU goes to capturing frames for the AI instead.
LiveCapture.active = 0
// Number of continuous translations running: the skeleton keeps drawing, but less often.
LiveCapture.slow = 0

export function pct(p) {
  return `${Math.round((p || 0) * 100)}%`
}
