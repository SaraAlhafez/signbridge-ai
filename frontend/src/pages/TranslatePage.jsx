// TranslatePage.jsx - Camera-Based Sign Language Translator
//
// Features:
//   1. Webcam starts automatically upon opening the page.
//   2. User performs any supported sign in front of the camera without prior word selection.
//   3. The AI recognizes the performed sign automatically.
//   4. The recognized sign is prominently displayed directly BELOW the camera view:
//        "Detected sign: [SIGN]"
//   5. Displayed text updates dynamically whenever a new sign is recognized.
//   6. Automatic Text-to-Speech speaks recognized signs aloud via Web Speech API.
//   7. Sentence builder constructs the full translated sentence with Speak & Clear controls.

import React, { useRef, useState, useEffect, useCallback } from 'react'
import { Link } from 'react-router-dom'
import * as mpHands from '@mediapipe/hands'
import { useSignCatalog, useSentenceRecorder, MAX_SENTENCE_SECONDS, LiveCapture } from '../lib/signbridgeApi.js'
import { signLabel } from '../lib/signs25.js'
import SentenceResult from '../components/SentenceResult.jsx'
import LookalikeTip from '../components/LookalikeTip.jsx'
import './PracticePage.css'
import './TranslateLive.css'

// Continuous translation sends 10 frames a second: as accurate as 15 in testing (single signs
// 78% vs 75%), and a third less work for the laptop, so words are not delayed.
const LIVE_FPS = 10

const HandsClass = mpHands.Hands || mpHands.default?.Hands || window.Hands
const HAND_CONNECTIONS = mpHands.HAND_CONNECTIONS || mpHands.default?.HAND_CONNECTIONS || [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
]

const LANDMARK_COLORS = {
  wrist: '#ffffff',
  thumb: '#fb7185',
  index: '#38bdf8',
  middle: '#4ade80',
  ring: '#c084fc',
  pinky: '#fbbf24',
}

function getLandmarkColor(idx) {
  if (idx === 0) return LANDMARK_COLORS.wrist
  if (idx <= 4) return LANDMARK_COLORS.thumb
  if (idx <= 8) return LANDMARK_COLORS.index
  if (idx <= 12) return LANDMARK_COLORS.middle
  if (idx <= 16) return LANDMARK_COLORS.ring
  return LANDMARK_COLORS.pinky
}

export default function TranslatePage() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const handsRef = useRef(null)
  const animFrameIdRef = useRef(null)

  // Camera & Backend state
  const [cameraActive, setCameraActive] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const [backendOnline, setBackendOnline] = useState(null)
  const [backendUrl, setBackendUrl] = useState('http://localhost:8001')
  const [predicting, setPredicting] = useState(false)
  const [isRecordingSign, setIsRecordingSign] = useState(false)
  const [recordingProgress, setRecordingProgress] = useState(0)

  // Recognition state
  const [detectedSign, setDetectedSign] = useState('')
  const [detectedConfidence, setDetectedConfidence] = useState(0)
  const [framingHint, setFramingHint] = useState('')   // "I can't see your hands" from the backend
  const [suggestions, setSuggestions] = useState([])   // "Did you mean…?" when the AI is unsure
  const [lookalikeHint, setLookalikeHint] = useState('')   // how two look-alike signs differ

  const chooseSuggestion = (sign) => {
    setTranslatedSentence((prev) => [...prev, sign])
    setDetectedSign(sign)
    setDetectedConfidence(0)
    setSuggestions([])
    speakWord(sign)
  }

  // ---- Continuous live translation -------------------------------------------------
  // Frames stream to the backend while the camera is on; the backend cuts out each sign
  // when the hands go down (like the dataset clips: rest - sign - rest) and returns it.
  const liveRef = useRef(null)
  const [liveState, setLiveState] = useState('idle')      // idle | running | stopping
  // true while the backend sees raised hands that the hand tracker can't find (hands below
  // the picture edge) - the main reason live translation gave no word or a wrong one
  const [handsCutOff, setHandsCutOff] = useState(false)
  const [signingNow, setSigningNow] = useState(false)     // hands up: "Recognizing…"
  const [paused, setPaused] = useState(false)             // the learner pressed Pause
  // Hand points from the backend's tracker: while translating live the page draws these
  // instead of running a second hand tracker in the browser (that doubled the laptop's work).
  const serverHandsRef = useRef({ hands: [], at: 0 })
  const liveHandlerRef = useRef(null)

  const handleLiveWords = (words) => {
    (words || []).forEach((w) => {
      setLookalikeHint(w.hint || '')
      if (w.sign) {
        setTranslatedSentence((prev) => [...prev, w.sign])
        setDetectedSign(w.sign)
        setDetectedConfidence(w.confidence || 0)
        setSuggestions([])
        speakWord(w.sign)
      } else {
        // a sign was made but the AI isn't sure which: offer its best guesses
        setSuggestions((w.top_predictions || []).filter(([, p]) => p >= 0.05).slice(0, 3))
      }
    })
  }
  liveHandlerRef.current = handleLiveWords

  const stopLive = async () => {
    const live = liveRef.current
    if (!live) return
    setLiveState('stopping')
    try {
      const res = await live.finish({ mode: 'live' })
      liveHandlerRef.current(res.words)
      setFramingHint(res.framing_hint || '')
    } catch (e) {
      console.warn('Live translation stop error:', e)
    }
    liveRef.current = null
    setHandsCutOff(false)
    setSigningNow(false)
    serverHandsRef.current = { hands: [], at: 0 }
    setLiveState('idle')
  }

  const startLive = async () => {
    if (!videoRef.current || liveRef.current) return
    setFramingHint('')
    setSuggestions([])
    const live = new LiveCapture(backendUrl, videoRef.current, LIVE_FPS, {
      live: true,
      vocab: vocabRef.current === 'demo' ? 'demo' : '',
      // Session lost (AI service restarted): drop it; the auto-start effect opens a new one
      onError: () => {
        live.cancel()
        setTimeout(() => {
          if (liveRef.current === live) { liveRef.current = null; setLiveState('idle') }
        }, 1000)
      },
      onResponse: (r) => {
        if (r.words && r.words.length) liveHandlerRef.current(r.words)
        if (typeof r.hands_cut_off === 'boolean') setHandsCutOff(r.hands_cut_off)
        if (typeof r.signing === 'boolean') setSigningNow(r.signing)
        if (r.hand_points) {
          serverHandsRef.current = {
            hands: Object.values(r.hand_points).map((pts) => pts.map(([x, y]) => ({ x, y }))),
            at: performance.now(),
          }
        }
        if (r.full) stopLive()                     // 3-minute limit per session
      },
    })
    liveRef.current = live
    setLiveState('running')
    try {
      await live.start()
      startFailuresRef.current = 0
      setCameraError('')
    } catch (e) {
      live.cancel()
      liveRef.current = null
      startFailuresRef.current += 1
      if (startFailuresRef.current >= 3) {
        // give up after 3 tries in a row (no loop); the learner presses Start translating
        startFailuresRef.current = 0
        setPaused(true)
        setCameraError("Couldn't start live translation. Check that the AI service is running, then press Start translating.")
        setLiveState('idle')
      } else {
        // the AI service may be busy for a moment: the auto-start effect tries again
        setTimeout(() => setLiveState('idle'), 2000)
        setLiveState('retrying')
      }
    }
  }
  const startFailuresRef = useRef(0)

  useEffect(() => () => { liveRef.current?.cancel() }, [])
  const [translatedSentence, setTranslatedSentence] = useState([])
  // The old fixed-window auto-recording is replaced by continuous live translation below
  const [autoDetect, setAutoDetect] = useState(false)
  const [voiceEnabled, setVoiceEnabled] = useState(true)

  // Continuous (sentence) mode: several signs with short pauses, recognised in order
  // 'tap' = One sign: press, 2-1 countdown, one sign (the clip shape the model was trained on,
  //         like Teacher Mode - the most reliable way); 'single' = Live words; 'sentence'
  const [mode, setMode] = useState('tap')
  // 'demo' = only the signs the model reads best (unseen signers: 92% vs 82% for all 100)
  const [vocab, setVocab] = useState('demo')
  const vocabRef = useRef('demo')
  vocabRef.current = vocab
  const [countdown, setCountdown] = useState(null)
  const tapTimerRef = useRef(null)
  useEffect(() => () => { if (tapTimerRef.current) clearTimeout(tapTimerRef.current) }, [])
  const [sentenceResult, setSentenceResult] = useState(null)

  const trackedHandsRef = useRef([])
  const lastHandsSeenTimeRef = useRef(0)
  const lastSpokenSignRef = useRef('')
  const lastSpokenTimeRef = useRef(0)
  const autoLoopTimerRef = useRef(null)
  const isEvaluatingRef = useRef(false)

  // Text to Speech
  const speakWord = useCallback((text) => {
    if (!voiceEnabled || !('speechSynthesis' in window) || !text) return
    try {
      window.speechSynthesis.cancel()
      const u = new SpeechSynthesisUtterance(text)
      u.lang = 'en-US'
      u.rate = 1.0
      u.pitch = 1.0

      const voices = window.speechSynthesis.getVoices()
      if (voices && voices.length > 0) {
        const preferred = voices.find(
          (v) =>
            (v.lang === 'en-US' || v.lang === 'en-GB' || v.lang.startsWith('en')) &&
            !v.lang.toLowerCase().includes('zh') &&
            !v.name.toLowerCase().includes('chinese')
        )
        if (preferred) u.voice = preferred
      }

      window.speechSynthesis.speak(u)
    } catch (e) {}
  }, [voiceEnabled])

  // 1. Backend Health Check (8001 first, fallback to 8000)
  useEffect(() => {
    let cancelled = false
    const checkHealth = async () => {
      for (const url of ['http://localhost:8001', 'http://localhost:8000']) {
        try {
          const res = await fetch(`${url}/api/health`, { signal: AbortSignal.timeout(2500) })
          if (res.ok) {
            if (!cancelled) {
              setBackendUrl(url)
              setBackendOnline(true)
            }
            return
          }
        } catch (e) {}
      }
      if (!cancelled) setBackendOnline(false)
    }
    checkHealth()
    const timer = setInterval(checkHealth, 7000)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [])

  // 2. Initialize MediaPipe Hands
  useEffect(() => {
    if (!HandsClass) return

    const hands = new HandsClass({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
    })

    hands.setOptions({
      maxNumHands: 2,
      modelComplexity: 1,
      minDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
    })

    hands.onResults((results) => {
      trackedHandsRef.current = results.multiHandLandmarks || []
      if (trackedHandsRef.current.length > 0) {
        lastHandsSeenTimeRef.current = Date.now()
      }
    })

    handsRef.current = hands
    return () => {
      try { hands.close() } catch (e) {}
    }
  }, [])

  // 3. Canvas Render Loop: Neon Hands Skeleton + Floating HUD
  useEffect(() => {
    let active = true

    const render = () => {
      if (!active) return

      const canvas = canvasRef.current
      const video = videoRef.current

      if (canvas && video && video.readyState >= 2) {
        // Same drawing as Teacher Mode: the canvas matches the on-screen (square, cropped)
        // camera view, and points are mapped the way object-fit: cover crops the video.
        const cw = canvas.clientWidth || 640
        const ch = canvas.clientHeight || 640
        if (canvas.width !== cw || canvas.height !== ch) {
          canvas.width = cw
          canvas.height = ch
        }
        const ctx = canvas.getContext('2d')
        ctx.clearRect(0, 0, cw, ch)

        const vw = video.videoWidth || 640
        const vh = video.videoHeight || 480
        let renderW = cw, renderH = ch, offsetX = 0, offsetY = 0
        if (vw / vh > cw / ch) { renderW = ch * (vw / vh); offsetX = (renderW - cw) / 2 }
        else { renderH = cw / (vw / vh); offsetY = (renderH - ch) / 2 }
        const mapPoint = (pt) => ({ x: (1 - pt.x) * renderW - offsetX, y: pt.y * renderH - offsetY })

        // While translating live, draw the backend's hand points (fresh ones only); otherwise
        // the browser's own tracker.
        const server = serverHandsRef.current
        const currentHands = LiveCapture.slow > 0
          ? (performance.now() - server.at < 600 ? server.hands : [])
          : trackedHandsRef.current
        if (currentHands && currentHands.length > 0) {
          currentHands.forEach((landmarks) => {
            ctx.save()
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)'
            ctx.lineWidth = 3
            ctx.lineCap = 'round'
            ctx.lineJoin = 'round'
            HAND_CONNECTIONS.forEach(([i, j]) => {
              const p1 = landmarks[i]
              const p2 = landmarks[j]
              if (p1 && p2) {
                const a = mapPoint(p1)
                const b = mapPoint(p2)
                ctx.beginPath()
                ctx.moveTo(a.x, a.y)
                ctx.lineTo(b.x, b.y)
                ctx.stroke()
              }
            })
            ctx.restore()

            landmarks.forEach((pt, idx) => {
              const s = mapPoint(pt)
              const isTip = idx === 4 || idx === 8 || idx === 12 || idx === 16 || idx === 20
              // soft lavender joints with a white ring; fingertips are white with a lavender ring
              ctx.beginPath()
              ctx.arc(s.x, s.y, isTip ? 6.5 : 4.5, 0, 2 * Math.PI)
              ctx.fillStyle = isTip ? '#ffffff' : '#a99fff'
              ctx.fill()
              ctx.lineWidth = 2
              ctx.strokeStyle = isTip ? '#8a82ff' : '#ffffff'
              ctx.stroke()
            })
          })
        }
      }

      animFrameIdRef.current = requestAnimationFrame(render)
    }

    render()
    return () => {
      active = false
      if (animFrameIdRef.current) cancelAnimationFrame(animFrameIdRef.current)
    }
  }, [detectedSign])

  // 4. Continuous MediaPipe Tracking Loop
  useEffect(() => {
    let active = true

    const trackLoop = async () => {
      if (!active) return

      if (
        cameraActive &&
        videoRef.current &&
        videoRef.current.readyState >= 2 &&
        handsRef.current &&
        LiveCapture.active === 0 &&  // paused while frames are being captured for the AI
        LiveCapture.slow === 0       // live translation draws the backend's hand points instead
      ) {
        try {
          await handsRef.current.send({ image: videoRef.current })
        } catch (e) {}
      }

      if (active) setTimeout(trackLoop, LiveCapture.slow > 0 ? 150 : 28)
    }

    if (cameraActive) trackLoop()
    return () => { active = false }
  }, [cameraActive])

  // 5. Automatic Sign Gesture Recognition (1.2-second temporal sequence)
  const evaluateSignGesture = useCallback(async () => {
    if (!streamRef.current || isEvaluatingRef.current || predicting) return
    isEvaluatingRef.current = true
    setPredicting(true)
    setIsRecordingSign(true)
    setRecordingProgress(0)

    let recorder = null
    const chunks = []

    try {
      recorder = new MediaRecorder(streamRef.current, { mimeType: 'video/webm' })
      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunks.push(e.data)
      }
      recorder.start(100)
    } catch (e) {
      console.warn('MediaRecorder error:', e)
    }

    // Live analysis while signing; the recording is the fallback
    let live = null
    if (recorder && videoRef.current) {
      live = new LiveCapture(backendUrl, videoRef.current)
      live.ready = live.start().then(() => true).catch(() => false)
    }

    const startTime = Date.now()
    // 3 s: dataset signs take ~2.3 s, but learners start ~0.8 s after "Sign now!", so 2.2 s
    // often stopped while the hand was still up (seen in live attempts 2026-12-16).
    const duration = 3000
    const interval = setInterval(() => {
      const elapsed = Date.now() - startTime
      const pct = Math.min(100, Math.round((elapsed / duration) * 100))
      setRecordingProgress(pct)
      if (elapsed >= duration) {
        clearInterval(interval)
        if (live) live.stopCapture()
        if (recorder && recorder.state === 'recording') recorder.stop()
      }
    }, 35)

    if (recorder) {
      recorder.onstop = async () => {
        setIsRecordingSign(false)
        setRecordingProgress(0)

        try {
          let data = null
          if (live && await live.ready) {
            try { data = await live.finish({ mode: 'sign', vocab: vocabRef.current === 'demo' ? 'demo' : undefined }) } catch (e) { data = null }
          }
          if (!data) {
            const blob = new Blob(chunks, { type: 'video/webm' })
            const formData = new FormData()
            formData.append('video', blob, 'gesture.webm')
            if (vocabRef.current === 'demo') formData.append('vocab', 'demo')

            const resp = await fetch(`${backendUrl}/api/predict_video`, {
              method: 'POST',
              body: formData,
              signal: AbortSignal.timeout(6000),
            })

            if (!resp.ok) throw new Error(`HTTP ${resp.status}`)
            data = await resp.json()
          }

          setFramingHint(data.framing_hint || '')
          setLookalikeHint(data.lookalike_hint || '')
          // When the AI isn't sure, offer its best guesses instead of showing nothing
          const unsure = !data.no_hands_detected && !data.predicted_sign
          setSuggestions(unsure
            ? (data.top_predictions || []).filter(([, p]) => p >= 0.05).slice(0, 3)
            : [])
          if (!data.no_hands_detected && data.predicted_sign && data.predicted_sign !== 'NO_HANDS') {
            const sign = data.predicted_sign
            const conf = data.confidence || 0

            setDetectedSign(sign)
            setDetectedConfidence(conf)
            setBackendOnline(true)

            const now = Date.now()
            if (sign !== lastSpokenSignRef.current || now - lastSpokenTimeRef.current > 2000) {
              lastSpokenSignRef.current = sign
              lastSpokenTimeRef.current = now
              speakWord(sign)

              setTranslatedSentence((prev) => [...prev, sign])
            }
          }
        } catch (err) {
          console.warn('Translator prediction error:', err)
        } finally {
          setPredicting(false)
          isEvaluatingRef.current = false
        }
      }
    } else {
      setTimeout(() => {
        setIsRecordingSign(false)
        setPredicting(false)
        isEvaluatingRef.current = false
      }, 500)
    }
  }, [backendUrl, predicting, speakWord])

  const { catalog, demoSigns } = useSignCatalog(backendOnline ? backendUrl : null)
  const sentence = useSentenceRecorder({ streamRef, backendUrl, videoRef })

  const startSentence = () => {
    setSentenceResult(null)
    sentence.start({
      onResult: (data) => {
        if (!data) return
        setSentenceResult(data)
        if (data.sentence) speakWord(data.sentence)
      },
    })
  }

  // 6. Auto-Recognition Loop when hands are active (single-sign mode only)
  useEffect(() => {
    if (!cameraActive || !autoDetect || mode !== 'single') return

    autoLoopTimerRef.current = setInterval(() => {
      const handsRecentlySeen = Date.now() - lastHandsSeenTimeRef.current < 800
      if (handsRecentlySeen && !isEvaluatingRef.current && !predicting && !isRecordingSign) {
        evaluateSignGesture()
      }
    }, 2200)

    return () => {
      if (autoLoopTimerRef.current) clearInterval(autoLoopTimerRef.current)
    }
  }, [cameraActive, autoDetect, mode, predicting, isRecordingSign, evaluateSignGesture])

  // 7. Camera Lifecycle (Starts automatically on page mount!)
  const startCamera = async () => {
    setCameraError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: 'user' },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      setCameraActive(true)
    } catch (err) {
      setCameraError('Camera access required. Please allow webcam permission in your browser.')
    }
  }

  const stopCamera = () => {
    if (liveRef.current) { liveRef.current.cancel(); liveRef.current = null; setLiveState('idle') }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    if (videoRef.current) videoRef.current.srcObject = null
    setCameraActive(false)
    setPredicting(false)
    setIsRecordingSign(false)
  }

  useEffect(() => {
    startCamera()
    return () => { stopCamera() }
  }, [])

  // Translate continuously as soon as the camera and the AI are ready (like a live caption);
  // Pause stops it until the learner resumes.
  useEffect(() => {
    if (cameraActive && backendOnline && mode === 'single' && !paused && liveState === 'idle' && !liveRef.current) {
      startLive()
    }
  }, [cameraActive, backendOnline, mode, paused, liveState])

  const pauseLive = () => { setPaused(true); stopLive() }

  // Changing the vocabulary while translating live: reopen the session with the new list
  useEffect(() => {
    if (liveRef.current && liveState === 'running') stopLive()
  }, [vocab])

  // One sign: 2-1 countdown, then a 3 s recording (hands down, sign, hands down)
  const tapBusy = countdown !== null || isRecordingSign || predicting
  const startTap = () => {
    if (!cameraActive || tapBusy || backendOnline === false) return
    setSuggestions([])
    setFramingHint('')
    let n = 2
    setCountdown(n)
    const step = () => {
      n -= 1
      if (n > 0) {
        setCountdown(n)
        tapTimerRef.current = setTimeout(step, 800)
      } else {
        setCountdown(null)
        evaluateSignGesture()
      }
    }
    tapTimerRef.current = setTimeout(step, 800)
  }
  const resumeLive = () => { setCameraError(''); setPaused(false) }
  const clearTranslation = () => {
    setTranslatedSentence([]); setDetectedSign(''); setDetectedConfidence(0); setSuggestions([]); setFramingHint('')
    setLookalikeHint('')
  }

  const sentenceText = (() => {
    if (!translatedSentence.length) return ''
    const t = translatedSentence.map((w) => w.toLowerCase()).join(' ')
    return t.charAt(0).toUpperCase() + t.slice(1)
  })()

  const live = liveState === 'running'
  const statusText = !cameraActive ? 'Camera off'
    : mode === 'tap' ? (countdown !== null ? `Get ready… ${countdown}` : isRecordingSign ? 'Sign now!' : predicting ? 'Reading your sign…' : 'Ready when you are')
    : mode === 'sentence' ? (sentence.state === 'recording' ? 'Recording your sentence…' : sentence.state === 'analysing' ? 'Translating your sentence…' : 'Ready for a sentence')
    : backendOnline === false ? 'Waiting for the AI service…'
    : liveState === 'stopping' ? 'Finishing…'
    : liveState === 'retrying' ? 'Connecting to the AI…'
    : !live ? 'Paused'
    : signingNow ? 'Recognizing…'
    : 'Watching for your next sign'
  const statusBusy = (live && signingNow) || tapBusy || sentence.state === 'recording' || sentence.state === 'analysing'

  return (
    <main className="tl-page page-wrapper">
      <div className="tl-wrap">
        <header className="tl-head">
          <div>
            <h1 className="tl-title">
              <span className="tl-title-mark" aria-hidden="true">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M18 11V6a2 2 0 0 0-4 0v5" /><path d="M14 10V4a2 2 0 0 0-4 0v6" /><path d="M10 10.5V6a2 2 0 0 0-4 0v8" />
                  <path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15" />
                </svg>
              </span>
              Translator
            </h1>
            <p className="tl-sub">
              {mode === 'tap' ? 'Press Translate a sign, wait for the countdown, then make one sign.'
                : mode === 'single' ? 'Sign in front of the camera. Each word appears as soon as you lower your hands.'
                : 'Sign a few words in a row with a short pause between them.'}
            </p>
          </div>
          <div className="tl-head-side">
            <div className="tl-modes" role="group" aria-label="Translate one sign at a time or a whole sentence">
              <button type="button" aria-pressed={mode === 'tap'} onClick={() => { sentence.cancel(); if (liveRef.current) stopLive(); setMode('tap') }}>One sign</button>
              <button type="button" aria-pressed={mode === 'single'} onClick={() => { sentence.cancel(); setMode('single') }}>Live</button>
              <button type="button" aria-pressed={mode === 'sentence'} onClick={() => { if (liveRef.current) stopLive(); setMode('sentence') }}>Sentence</button>
            </div>
            {mode !== 'sentence' && demoSigns.length > 0 && (
              <div className="tl-modes tl-vocab-switch" role="group" aria-label="Which signs to recognise">
                <button type="button" aria-pressed={vocab === 'demo'} onClick={() => setVocab('demo')}
                  title="Only the signs I recognise best: more accurate">Best {demoSigns.length}</button>
                <button type="button" aria-pressed={vocab === 'all'} onClick={() => setVocab('all')}>All {catalog.length}</button>
              </div>
            )}
            <Link to="/practice" className="tl-teacher-link">AI Teacher →</Link>
          </div>
        </header>

        {backendOnline === false && (
          <div className="alert alert-danger tl-error" style={{ marginBottom: 'var(--space-6)' }}>
            <div>
              <strong>The AI service isn't running yet.</strong> Start it with{' '}
              <code>cd C:\asl_citizen_download; .\venv\Scripts\uvicorn.exe main:app --app-dir backend --port 8001</code>
            </div>
          </div>
        )}

        <section className="tl-stage" aria-label="Camera and translation">
          <div className="tl-camera">
            <video ref={videoRef} autoPlay playsInline muted />
            <canvas ref={canvasRef} />
            <span className="tl-corner tl-tl" aria-hidden="true" />
            <span className="tl-corner tl-tr" aria-hidden="true" />
            <span className="tl-corner tl-bl" aria-hidden="true" />
            <span className="tl-corner tl-br" aria-hidden="true" />

            {cameraActive && (
              <div className="tl-cam-top">
                <span className="tl-pill"><span className={`tl-dot ${live || isRecordingSign || sentence.state === 'recording' ? 'is-live' : ''}`} />{live || isRecordingSign || sentence.state === 'recording' ? 'Live camera' : 'Camera on'}</span>
                <button type="button" className="tl-icon-btn" aria-pressed={voiceEnabled}
                  aria-label={voiceEnabled ? 'Mute the spoken words' : 'Speak each word aloud'}
                  title={voiceEnabled ? 'Voice on' : 'Voice off'} onClick={() => setVoiceEnabled((v) => !v)}>
                  {voiceEnabled ? (
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M11 5 6 9H3v6h3l5 4V5Z" /><path d="M15.5 8.5a5 5 0 0 1 0 7" /><path d="M18.5 5.5a9 9 0 0 1 0 13" /></svg>
                  ) : (
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M11 5 6 9H3v6h3l5 4V5Z" /><path d="m22 9-6 6" /><path d="m16 9 6 6" /></svg>
                  )}
                </button>
              </div>
            )}

            {cameraActive && live && handsCutOff && (
              <div className="tl-cutoff" role="alert">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 9v4" /><path d="M12 17h.01" /><path d="M10.3 3.9 2 18a2 2 0 0 0 1.7 3h16.6a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" /></svg>
                <span><strong>I can't see your hands.</strong> They're below the picture. Move back until your waist shows.</span>
              </div>
            )}

            {cameraActive && mode === 'tap' && (countdown !== null || isRecordingSign) && (
              <div className="tl-countdown" aria-hidden="true">
                {countdown !== null
                  ? <span key={countdown} className="tl-countdown-num">{countdown}</span>
                  : <span className="tl-countdown-go">Sign now!</span>}
              </div>
            )}

            {!cameraActive && (
              <div className="tl-cam-idle">
                <h2>The camera is off</h2>
                <p>Allow camera access so I can see your signs.</p>
                <button type="button" className="tl-btn is-primary" onClick={startCamera}>Start camera</button>
              </div>
            )}
          </div>

          {/* The translation card floats over the camera's bottom edge */}
          {(mode === 'single' || mode === 'tap') && (
            <div className="tl-card" role="status" aria-live="polite">
              <div className="tl-card-top">
                <span className="tl-status"><span className={`tl-dot ${statusBusy ? 'is-busy' : live ? 'is-live' : ''}`} />{statusText}</span>
                <button type="button" className="tl-speak" aria-label="Say the sentence aloud"
                  onClick={() => speakWord(sentenceText)} disabled={!translatedSentence.length}>
                  <svg width="24" height="24" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" aria-hidden="true"><path d="M11 5 6 9H3v6h3l5 4V5Z" /><path d="M15.5 8.5a5 5 0 0 1 0 7" fill="none" strokeLinecap="round" strokeWidth="2.2" /><path d="M18.5 5.5a9 9 0 0 1 0 13" fill="none" strokeLinecap="round" strokeWidth="2.2" /></svg>
                </button>
              </div>

              {translatedSentence.length ? (
                <>
                  <div className="tl-chips">
                    {translatedSentence.map((w, i) => <span key={`${i}-${w}`} className="tl-chip">{signLabel(w)}</span>)}
                  </div>
                  <hr className="tl-divider" />
                  <p className="tl-sentence">{sentenceText}</p>
                  {detectedSign && detectedConfidence > 0 && (
                    <p className="tl-meta">Last sign {signLabel(detectedSign)}, {Math.round(detectedConfidence * 100)}% sure</p>
                  )}
                </>
              ) : (
                <p className="tl-placeholder">
                  {mode === 'tap'
                    ? 'Press Translate a sign. After the countdown, start with your hands down, make one sign, then lower your hands.'
                    : 'Start with your hands down, make a sign, then lower your hands. Your words will pop up here.'}
                </p>
              )}

              {suggestions.length > 0 && (
                <div className="tl-suggest">
                  <p>I'm not sure about that one. Did you mean:</p>
                  <div className="tl-suggest-row">
                    {suggestions.map(([name, p]) => (
                      <button key={name} type="button" onClick={() => chooseSuggestion(name)}>
                        {name}<span className="tl-suggest-pct">{Math.round(p * 100)}%</span>
                      </button>
                    ))}
                    <button type="button" className="tl-none" onClick={() => setSuggestions([])}>None of these</button>
                  </div>
                </div>
              )}
              <LookalikeTip hint={lookalikeHint} />
              {framingHint && !live && <p className="tl-hint" role="alert">{framingHint}</p>}
            </div>
          )}

          <div className="tl-controls">
            {mode === 'tap' ? (
              <>
                <button type="button" className="tl-btn" onClick={clearTranslation} disabled={!translatedSentence.length && !suggestions.length}>
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M3 6h18" /><path d="M8 6V4h8v2" /><path d="M19 6l-1 14H6L5 6" /><path d="M10 11v6" /><path d="M14 11v6" /></svg>
                  Clear
                </button>
                <button type="button" className="tl-btn is-primary tl-btn-big" onClick={startTap}
                  disabled={!cameraActive || tapBusy || backendOnline === false}>
                  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M18 11V6a2 2 0 0 0-4 0v5" /><path d="M14 10V4a2 2 0 0 0-4 0v6" /><path d="M10 10.5V6a2 2 0 0 0-4 0v8" />
                    <path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15" />
                  </svg>
                  {countdown !== null ? `Get ready… ${countdown}` : isRecordingSign ? 'Signing…' : predicting ? 'Reading…' : 'Translate a sign'}
                </button>
              </>
            ) : mode === 'single' ? (
              <>
                <button type="button" className="tl-btn" onClick={clearTranslation} disabled={!translatedSentence.length && !suggestions.length}>
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M3 6h18" /><path d="M8 6V4h8v2" /><path d="M19 6l-1 14H6L5 6" /><path d="M10 11v6" /><path d="M14 11v6" /></svg>
                  Clear
                </button>
                {live || liveState === 'stopping' ? (
                  <button type="button" className="tl-btn is-stop" onClick={pauseLive} disabled={liveState === 'stopping'}>
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="5" width="4" height="14" rx="1.5" /><rect x="14" y="5" width="4" height="14" rx="1.5" /></svg>
                    {liveState === 'stopping' ? 'Pausing…' : 'Pause'}
                  </button>
                ) : (
                  <button type="button" className="tl-btn is-primary" onClick={resumeLive} disabled={!cameraActive || backendOnline === false}>
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M7 4.5v15a1 1 0 0 0 1.5.86l12-7.5a1 1 0 0 0 0-1.72l-12-7.5A1 1 0 0 0 7 4.5Z" /></svg>
                    {paused ? 'Resume' : 'Start translating'}
                  </button>
                )}
              </>
            ) : sentence.state === 'recording' ? (
              <button type="button" className="tl-btn is-stop" onClick={() => sentence.stop()}>
                Stop and translate ({Math.floor(sentence.elapsed)}s)
              </button>
            ) : (
              <button type="button" className="tl-btn is-primary" onClick={startSentence}
                disabled={!cameraActive || sentence.state === 'analysing' || backendOnline === false}>
                {sentence.state === 'analysing' ? 'Translating your sentence…' : 'Start sentence'}
              </button>
            )}
          </div>
          <p className="tl-tip">Sit back so the camera shows you from your head to your waist. Sign once at a normal speed, then lower your hands.</p>
          {cameraError && <div className="alert alert-danger tl-error">{cameraError}</div>}
          {mode === 'sentence' && sentence.error && <div className="alert alert-danger tl-error">{sentence.error}</div>}
        </section>

        {mode === 'sentence' && (
          <div className="tl-sentence-area">
            {!sentenceResult && sentence.state !== 'analysing' && (
              <div className="sentence-result is-empty">
                <p className="sentence-result-title" style={{ fontWeight: 700, color: 'var(--color-text-primary)' }}>Sign several words in a row</p>
                <p className="sentence-result-hint">
                  Press Start sentence, then sign each word with a short pause between them: lower your
                  hands briefly after each sign. Press Stop when you're done (up to {MAX_SENTENCE_SECONDS} seconds).
                </p>
              </div>
            )}
            {sentence.state === 'analysing' && (
              <div className="sentence-result is-empty" role="status">
                <p className="sentence-result-hint">Finding each sign and translating them in order…</p>
              </div>
            )}
            {sentenceResult && sentence.state !== 'analysing' && (
              <SentenceResult result={sentenceResult} onSpeak={speakWord} />
            )}
          </div>
        )}

        <section className="tl-vocab" aria-label="Signs the AI knows">
          <h2>
            {vocab === 'demo' && mode !== 'sentence' && demoSigns.length
              ? `The ${demoSigns.length} signs I recognise best`
              : `The ${catalog.length} signs I know`}
          </h2>
          <div className="tl-vocab-list">
            {(vocab === 'demo' && mode !== 'sentence' && demoSigns.length ? demoSigns : catalog.map((s) => s.id)).map((id) => (
              <span key={id} className={detectedSign === id ? 'is-hit' : ''}>{signLabel(id)}</span>
            ))}
          </div>
        </section>
      </div>
    </main>
  )
}
