// PracticePage.jsx - AI Sign Language Teacher
//
// Features:
//   1. EXACT Camera Layout:
//      - Exactly ONE large square camera area.
//      - The live webcam fills this square.
//      - MediaPipe hand landmarks overlaid directly on the camera.
//      - A small 3D human teacher avatar overlaid inside the bottom-right corner of the same camera square.
//      - Zero separate black boxes underneath or beside the camera.
//   2. Realistic 3D Human Avatar Teacher:
//      - Studio-quality human 3D model (Sarah / Alex) with natural face, hair, clothing, and hands.
//      - Natural speaking mouth viseme articulation and facial expressions.
//      - Continuous breathing and natural blinking.
//   3. Interactive AI Sign Teacher:
//      - Webcam starts automatically.
//      - No word selection needed: simply perform any supported sign.
//      - AI automatically recognizes the sign from temporal sequence.
//      - If correct: avatar speaks "Excellent! Your [SIGN] sign is correct!" and celebrates.
//      - If incorrect: avatar speaks specific anatomical correction and demonstrates the correct sign movement.

import React, { useRef, useState, useEffect, useCallback } from 'react'
import { Link, useParams, useNavigate } from 'react-router-dom'
import * as mpHands from '@mediapipe/hands'
import { SIGNS } from './LearnPage.jsx'
import { useSignCatalog, LiveCapture } from '../lib/signbridgeApi.js'
import { signLabel } from '../lib/signs25.js'
import SentencePractice from '../components/SentencePractice.jsx'
import '../components/SentenceResult.css'
import AvatarViewer, { AVATAR_OPTIONS } from '../components/AvatarViewer.jsx'
import LookalikeTip from '../components/LookalikeTip.jsx'
import './PracticePage.css'

// Safe extraction of MediaPipe Hands classes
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

// Gentle pleasant chime on success
function playChime() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext
    if (!AudioCtx) return
    const ctx = new AudioCtx()
    const now = ctx.currentTime
    const osc1 = ctx.createOscillator()
    const osc2 = ctx.createOscillator()
    const gain = ctx.createGain()

    osc1.type = 'sine'
    osc1.frequency.setValueAtTime(523.25, now)
    osc1.frequency.exponentialRampToValueAtTime(783.99, now + 0.12)

    osc2.type = 'triangle'
    osc2.frequency.setValueAtTime(1046.5, now + 0.08)

    gain.gain.setValueAtTime(0.22, now)
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.45)

    osc1.connect(gain)
    osc2.connect(gain)
    gain.connect(ctx.destination)

    osc1.start(now)
    osc2.start(now + 0.08)
    osc1.stop(now + 0.45)
    osc2.stop(now + 0.45)
  } catch (e) {}
}

const COUNTDOWN_FROM = 2

const VERDICT_BADGE = {
  match: 'Excellent',
  close: 'Good',
  different: 'Not a match',
  unclear: 'Unclear',
  no_hands: 'No hands seen',
  still: 'No movement',
  error: 'Not checked',
}

function pct(p) {
  return `${Math.round((p || 0) * 100)}%`
}

function ordinal(n) {
  return ['first', 'second', 'third'][n - 1] || `#${n}`
}

function verdictHeadline(r) {
  switch (r.verdict) {
    case 'match': return `Excellent: a clear ${r.target}`
    case 'close': return `Good: recognizable as ${r.target}`
    case 'different': return `That looked more like ${r.topSign} than ${r.target}`
    case 'unclear': return "The AI couldn't tell which sign that was"
    case 'no_hands': return "Your hands weren't visible"
    case 'still': return "Your hands didn't move enough"
    default: return "Your attempt wasn't checked"
  }
}

function ReliabilityNote({ sign, reliability }) {
  if (!reliability || reliability.level === 'high') return null
  const { test_correct: c, test_total: n, often_confused_with: confused = [] } = reliability
  const mixups = confused.length ? `, usually mistaking it for ${confused.join(' or ')}` : ''
  return (
    <p className={`reliability-note level-${reliability.level}`}>
      {reliability.level === 'low'
        ? `The AI often gets ${sign} wrong: it was right ${c} of ${n} times in testing${mixups}. If your sign matches the example, it may well be fine.`
        : `The AI is less sure about ${sign}: it was right ${c} of ${n} times in testing${mixups}.`}
    </p>
  )
}

function signFromParam(param) {
  if (!param) return ''
  let decoded = param
  try { decoded = decodeURIComponent(param) } catch (e) {}
  const upper = decoded.trim().toUpperCase()
  // The full list comes from the loaded model (up to 100 signs); unknown ids are rejected
  // later against that catalog, so only a basic shape check is done here.
  return /^[A-Z][A-Z ]{0,19}$/.test(upper) ? upper : ''
}

export default function PracticePage() {
  const { signId } = useParams()
  const navigate = useNavigate()

  // Practice target (Teacher Mode is target-first: choose -> watch -> sign)
  const [targetSign, setTargetSign] = useState(() => signFromParam(signId))
  const [guide, setGuide] = useState(null)
  const [guideError, setGuideError] = useState(false)
  const [clipIndex, setClipIndex] = useState(0)
  const [clipError, setClipError] = useState(false)
  const [clipSlow, setClipSlow] = useState(false)
  const [clipMirror, setClipMirror] = useState(false)
  const refVideoRef = useRef(null)

  // 3-2-1 countdown before each recorded attempt
  const [countdown, setCountdown] = useState(null)
  const countdownTimerRef = useRef(null)
  const countdownActiveRef = useRef(false)

  // Camera & Tracking refs
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const handsRef = useRef(null)
  const animFrameIdRef = useRef(null)

  // Floating celebration particles
  const particlesRef = useRef([])

  // Camera & Backend state
  const [cameraActive, setCameraActive] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const [backendOnline, setBackendOnline] = useState(null)
  const [backendUrl, setBackendUrl] = useState('http://localhost:8001')
  const [predicting, setPredicting] = useState(false)
  const [isRecordingSign, setIsRecordingSign] = useState(false)
  const [recordingProgress, setRecordingProgress] = useState(0)

  // Evaluation & Avatar state
  const [prediction, setPrediction] = useState(null)
  const [evaluationResult, setEvaluationResult] = useState(null)
  const [detectedSign, setDetectedSign] = useState('')
  const [isSuccess, setIsSuccess] = useState(false)
  const [isSpeaking, setIsSpeaking] = useState(false)
  const [teacherMessage, setTeacherMessage] = useState(() => {
    const initial = signFromParam(signId)
    return initial
      ? `Watch how ${initial} is signed, then press Record when you're ready.`
      : 'Choose a sign to practise. I will show you how it is done first.'
  })
  const [selectedAvatar, setSelectedAvatar] = useState('/avatar.glb')

  // Feature Toggles
  const [showSkeleton, setShowSkeleton] = useState(true)
  const [voiceEnabled, setVoiceEnabled] = useState(true)
  const [autoDetect, setAutoDetect] = useState(true)

  // Hand movement detection for auto-trigger
  const trackedHandsRef = useRef([])
  const lastHandsSeenTimeRef = useRef(0)
  const lastEvalFinishedTimeRef = useRef(0)
  const autoLoopTimerRef = useRef(null)
  const isEvaluatingRef = useRef(false)

  // Web Speech API Voice Feedback with natural avatar lip-sync
  const speakTeacherFeedback = useCallback((text) => {
    if (!voiceEnabled || !('speechSynthesis' in window)) return
    try {
      window.speechSynthesis.cancel()
      const u = new SpeechSynthesisUtterance(text)
      u.lang = 'en-US'
      u.rate = 1.0
      u.pitch = 1.05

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

      u.onstart = () => setIsSpeaking(true)
      u.onend = () => setIsSpeaking(false)
      u.onerror = () => setIsSpeaking(false)

      window.speechSynthesis.speak(u)
    } catch (e) {
      setIsSpeaking(false)
    }
  }, [voiceEnabled])

  // 1. Check AI Backend status on port 8001 (fallback 8000)
  useEffect(() => {
    let mounted = true
    const checkBackend = async () => {
      const ports = [8001, 8000]
      for (const p of ports) {
        try {
          const res = await fetch(`http://localhost:${p}/api/health`, { signal: AbortSignal.timeout(2000) })
          if (res.ok) {
            const data = await res.json()
            if (mounted) {
              setBackendUrl(`http://localhost:${p}`)
              setBackendOnline(true)
              return
            }
          }
        } catch (e) {}
      }
      if (mounted) setBackendOnline(false)
    }
    checkBackend()
    const timer = setInterval(checkBackend, 4000)
    return () => {
      mounted = false
      clearInterval(timer)
    }
  }, [])


  // 3. Initialize MediaPipe Hands
  useEffect(() => {
    if (!HandsClass) return
    const hands = new HandsClass({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
    })

    hands.setOptions({
      maxNumHands: 2,
      modelComplexity: 1,
      minDetectionConfidence: 0.60,
      minTrackingConfidence: 0.60,
    })

    hands.onResults((results) => {
      if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        trackedHandsRef.current = results.multiHandLandmarks
        lastHandsSeenTimeRef.current = Date.now()
      } else {
        trackedHandsRef.current = []
      }
    })

    handsRef.current = hands
    return () => {
      try {
        hands.close()
      } catch (e) {}
    }
  }, [])

  // 4. Trigger celebration particle burst
  const triggerCelebration = useCallback((x, y) => {
    const emojis = ['✨', '🌟', '👏', '💖', '🎉', '⭐']
    for (let i = 0; i < 22; i++) {
      particlesRef.current.push({
        x: x + (Math.random() - 0.5) * 80,
        y: y + (Math.random() - 0.5) * 60,
        vx: (Math.random() - 0.5) * 4.0,
        vy: -2.5 - Math.random() * 4.0,
        size: 18 + Math.random() * 16,
        emoji: emojis[Math.floor(Math.random() * emojis.length)],
        alpha: 1.0,
        rotation: Math.random() * Math.PI * 2,
        vRot: (Math.random() - 0.5) * 0.12,
      })
    }
  }, [])

  // 5. Canvas Render Loop: Neon Hand Skeleton Directly Over Live Camera
  useEffect(() => {
    let active = true

    const render = () => {
      if (!active) return

      const canvas = canvasRef.current
      const video = videoRef.current

      if (canvas && video && video.readyState >= 2) {
        const cw = canvas.clientWidth || 640
        const ch = canvas.clientHeight || 640
        if (canvas.width !== cw || canvas.height !== ch) {
          canvas.width = cw
          canvas.height = ch
        }

        const ctx = canvas.getContext('2d')
        ctx.clearRect(0, 0, cw, ch)

        // Exact object-fit: cover coordinate mapping
        const vw = video.videoWidth || 640
        const vh = video.videoHeight || 480
        const videoAspect = vw / vh
        const containerAspect = cw / ch

        let renderW = cw
        let renderH = ch
        let offsetX = 0
        let offsetY = 0

        if (videoAspect > containerAspect) {
          renderW = ch * videoAspect
          offsetX = (renderW - cw) / 2
        } else {
          renderH = cw / videoAspect
          offsetY = (renderH - ch) / 2
        }

        const mapPoint = (pt) => ({
          x: (1 - pt.x) * renderW - offsetX,
          y: pt.y * renderH - offsetY,
        })

        // Draw neon hand landmarks directly over user's hands
        const currentHands = trackedHandsRef.current
        if (showSkeleton && currentHands && currentHands.length > 0) {
          currentHands.forEach((landmarks) => {
            // Bones connecting joints
            ctx.save()
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)'
            ctx.lineWidth = 3
            ctx.shadowColor = '#6366f1'
            ctx.shadowBlur = 12
            ctx.lineCap = 'round'
            ctx.lineJoin = 'round'

            HAND_CONNECTIONS.forEach(([i, j]) => {
              const p1 = landmarks[i]
              const p2 = landmarks[j]
              if (p1 && p2) {
                const s1 = mapPoint(p1)
                const s2 = mapPoint(p2)
                ctx.beginPath()
                ctx.moveTo(s1.x, s1.y)
                ctx.lineTo(s2.x, s2.y)
                ctx.stroke()
              }
            })
            ctx.restore()

            // Colored joint nodes
            landmarks.forEach((pt, idx) => {
              const s = mapPoint(pt)
              const color = getLandmarkColor(idx)
              const isTip = idx === 4 || idx === 8 || idx === 12 || idx === 16 || idx === 20

              ctx.save()
              ctx.beginPath()
              ctx.arc(s.x, s.y, isTip ? 6 : 4, 0, 2 * Math.PI)
              ctx.fillStyle = color
              ctx.shadowColor = color
              ctx.shadowBlur = isTip ? 14 : 6
              ctx.fill()
              ctx.restore()
            })
          })
        }

        // Celebratory particles
        if (particlesRef.current.length > 0) {
          const remaining = []
          ctx.save()
          particlesRef.current.forEach((p) => {
            p.x += p.vx
            p.y += p.vy
            p.vy += 0.12
            p.alpha -= 0.016
            p.rotation += p.vRot

            if (p.alpha > 0) {
              ctx.save()
              ctx.globalAlpha = Math.max(0, p.alpha)
              ctx.translate(p.x, p.y)
              ctx.rotate(p.rotation)
              ctx.font = `${p.size}px serif`
              ctx.textAlign = 'center'
              ctx.textBaseline = 'middle'
              ctx.fillText(p.emoji, 0, 0)
              ctx.restore()
              remaining.push(p)
            }
          })
          ctx.restore()
          particlesRef.current = remaining
        }
      }

      animFrameIdRef.current = requestAnimationFrame(render)
    }

    render()
    return () => {
      active = false
      if (animFrameIdRef.current) cancelAnimationFrame(animFrameIdRef.current)
    }
  }, [showSkeleton])

  // 6. MediaPipe Tracking Loop (~35 FPS)
  useEffect(() => {
    let active = true

    const trackLoop = async () => {
      if (!active) return

      if (
        cameraActive &&
        videoRef.current &&
        videoRef.current.readyState >= 2 &&
        handsRef.current &&
        LiveCapture.active === 0   // paused while frames are being captured for the AI
      ) {
        try {
          await handsRef.current.send({ image: videoRef.current })
        } catch (e) {}
      }

      if (active) setTimeout(trackLoop, 28)
    }

    if (cameraActive) trackLoop()
    return () => { active = false }
  }, [cameraActive])

  // 7. Core AI Gesture Recognition: Temporal sequence analyzed by trained ASL GRU
  const evaluateSignGesture = useCallback(async () => {
    if (!streamRef.current || isEvaluatingRef.current || predicting) return
    isEvaluatingRef.current = true
    setPredicting(true)
    setIsRecordingSign(true)
    setRecordingProgress(0)

    let recorder = null
    const chunks = []

    // Try mimeTypes in order of browser support
    const mimeTypes = ['video/webm;codecs=vp8', 'video/webm', 'video/mp4', '']
    for (const mime of mimeTypes) {
      try {
        const opts = mime ? { mimeType: mime } : {}
        if (mime && !MediaRecorder.isTypeSupported(mime)) continue
        recorder = new MediaRecorder(streamRef.current, opts)
        break
      } catch (e) {
        console.warn('MediaRecorder mimeType failed:', mime, e)
      }
    }

    if (recorder) {
      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunks.push(e.data)
      }
      try {
        recorder.start(100)
      } catch (e) {
        console.warn('MediaRecorder start error:', e)
        recorder = null
      }
    }

    // Live analysis: frames are tracked while the learner signs, so the result is ready
    // almost as soon as recording stops. The recording above is kept as a fallback.
    let live = null
    if (recorder && videoRef.current) {
      live = new LiveCapture(backendUrl, videoRef.current)
      live.ready = live.start().then(() => true).catch(() => false)
    }

    const startTime = Date.now()
    const duration = 2200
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
            try { data = await live.finish({ mode: 'sign', target_sign: targetSign }) } catch (e) { data = null }
          }
          if (!data) {
            const blob = new Blob(chunks, { type: 'video/webm' })
            const formData = new FormData()
            formData.append('video', blob, 'gesture.webm')
            if (targetSign) formData.append('target_sign', targetSign)

            const resp = await fetch(`${backendUrl}/api/predict_video`, {
              method: 'POST',
              body: formData,
              signal: AbortSignal.timeout(20000),
            })

            if (!resp.ok) throw new Error(`HTTP ${resp.status}`)
            data = await resp.json()
          }
          const stage = data.diagnostics?.stage || ''

          let verdict = data.verdict
          if (!verdict) {
            if (data.no_hands_detected) verdict = 'no_hands'
            else if (stage === 'too_stationary') verdict = 'still'
            else if (stage === 'server_error' || stage === 'model_unavailable') verdict = 'error'
            else verdict = 'unclear'
          }

          let speech = data.feedback_speech || ''
          if (verdict === 'no_hands') speech = "I couldn't see your hands. Keep your hands, face and shoulders in the camera view."
          if (verdict === 'still') speech = 'Your hands stayed still. Sign with the full movement shown in the example.'

          const isCorrect = verdict === 'match' || verdict === 'close'   // close = recognizable, counts as a pass
          setEvaluationResult({
            verdict,
            target: data.target_sign || targetSign,
            targetRank: data.target_rank || null,
            targetProb: typeof data.target_probability === 'number' ? data.target_probability : null,
            topSign: data.predicted_sign || null,
            alternatives: Array.isArray(data.top_predictions) ? data.top_predictions : [],
            hints: Array.isArray(data.corrections) ? data.corrections : [],
            reliability: data.reliability || guide?.reliability || null,
            explanation: data.explanation || '',
            framingHint: data.framing_hint || null,
            lookalikeHint: data.lookalike_hint || '',
            speechText: speech,
          })

          setPrediction(data)
          setDetectedSign(targetSign)
          setBackendOnline(true)
          setIsSuccess(isCorrect)
          setTeacherMessage(speech)
          speakTeacherFeedback(speech)

          if (isCorrect) {
            playChime()
            triggerCelebration(320, 240)
          }
        } catch (err) {
          console.warn('Gesture prediction error:', err)
          const fallbackMsg = "The AI didn't answer in time. Check that the AI service is running, then try again."
          setEvaluationResult({
            verdict: 'error',
            target: targetSign,
            targetRank: null,
            targetProb: null,
            topSign: null,
            alternatives: [],
            hints: [],
            reliability: null,
            explanation: '',
            speechText: fallbackMsg,
          })
          setIsSuccess(false)
          setDetectedSign('')
          setTeacherMessage(fallbackMsg)
          speakTeacherFeedback(fallbackMsg)
        } finally {
          setIsRecordingSign(false)
          setPredicting(false)
          isEvaluatingRef.current = false
          lastEvalFinishedTimeRef.current = Date.now()
        }
      }
    } else {
      // Recorder could not be initialized — show user-visible error immediately
      const recErrMsg = "Your browser couldn't record from the camera. Reload the page and allow camera access, then try again."
      setEvaluationResult({
        verdict: 'error',
        target: targetSign,
        targetRank: null,
        targetProb: null,
        topSign: null,
        alternatives: [],
        hints: [],
        reliability: null,
        explanation: '',
        speechText: recErrMsg,
      })
      setIsSuccess(false)
      setDetectedSign('')
      setTeacherMessage(recErrMsg)
      speakTeacherFeedback(recErrMsg)
      setIsRecordingSign(false)
      setPredicting(false)
      isEvaluatingRef.current = false
      lastEvalFinishedTimeRef.current = Date.now()
    }
  }, [backendUrl, predicting, speakTeacherFeedback, triggerCelebration, targetSign, guide])

  // 7b. Countdown, then record. Every attempt (manual or auto) gets a 3-2-1 so the
  //     learner can get their hands into position before the 2.2 s capture starts.
  const cancelCountdown = useCallback(() => {
    if (countdownTimerRef.current) clearTimeout(countdownTimerRef.current)
    countdownTimerRef.current = null
    countdownActiveRef.current = false
    setCountdown(null)
  }, [])

  const startAttempt = useCallback(() => {
    if (!targetSign || !streamRef.current) return
    if (countdownActiveRef.current || isEvaluatingRef.current || predicting) return
    countdownActiveRef.current = true
    // Keep the previous result on screen until the new one arrives, so it can be read
    // even when Auto-Detect starts the next attempt straight away.
    setIsSuccess(false)
    setTeacherMessage(`Get ready to sign ${targetSign}.`)

    const tick = (n) => {
      if (!countdownActiveRef.current) return
      if (n === 0) {
        countdownActiveRef.current = false
        setCountdown(null)
        setTeacherMessage(`Sign ${targetSign} now.`)
        evaluateSignGesture()
        return
      }
      setCountdown(n)
      countdownTimerRef.current = setTimeout(() => tick(n - 1), 1000)
    }
    tick(COUNTDOWN_FROM)
  }, [targetSign, predicting, evaluateSignGesture])

  useEffect(() => () => cancelCountdown(), [cancelCountdown])

  // 7c. Choosing a sign: keep the URL in step so /practice/HELLO is shareable
  const selectTarget = useCallback((id) => {
    cancelCountdown()
    setTargetSign(id)
    setEvaluationResult(null)
    setDetectedSign('')
    setIsSuccess(false)
    setTeacherMessage(`Watch how ${id} is signed, then press Record when you're ready.`)
    navigate(`/practice/${encodeURIComponent(id)}`, { replace: true })
  }, [cancelCountdown, navigate])

  // Follow the URL if it changes (e.g. arriving from the Learn page)
  useEffect(() => {
    const fromUrl = signFromParam(signId)
    if (fromUrl && fromUrl !== targetSign) setTargetSign(fromUrl)
  }, [signId]) // eslint-disable-line react-hooks/exhaustive-deps

  // Signs come from the model actually loaded on the backend (25 or 100)
  const { catalog } = useSignCatalog(backendOnline ? backendUrl : null)
  const [practiceMode, setPracticeMode] = useState('single')   // 'single' | 'sentence'
  const [sentenceCountdown, setSentenceCountdown] = useState(null)

  // Reject a /practice/:signId the loaded model does not know
  useEffect(() => {
    if (targetSign && catalog.length && catalog[0].fromBackend && !catalog.some((s) => s.id === targetSign)) {
      setTargetSign('')
    }
  }, [catalog, targetSign])

  // 7d. Load the "how to sign it" guide for the chosen sign
  useEffect(() => {
    setClipIndex(0)
    setClipError(false)
    setGuide(null)
    setGuideError(false)
    if (!targetSign || backendOnline === false) return
    let cancelled = false
    fetch(`${backendUrl}/api/sign_guide/${encodeURIComponent(targetSign)}`, { signal: AbortSignal.timeout(4000) })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((data) => { if (!cancelled) setGuide(data) })
      .catch(() => { if (!cancelled) setGuideError(true) })
    return () => { cancelled = true }
  }, [targetSign, backendUrl, backendOnline])

  useEffect(() => {
    if (refVideoRef.current) refVideoRef.current.playbackRate = clipSlow ? 0.5 : 1
  }, [clipSlow, clipIndex, targetSign])

  // 8. Auto-Recognition Loop: Triggers evaluation automatically without interrupting active signs
  useEffect(() => {
    if (!cameraActive || !autoDetect || !targetSign) return

    autoLoopTimerRef.current = setInterval(() => {
      const handsRecentlySeen = Date.now() - lastHandsSeenTimeRef.current < 1200
      const cooldownElapsed = Date.now() - lastEvalFinishedTimeRef.current > 3500
      if (
        handsRecentlySeen &&
        cooldownElapsed &&
        !countdownActiveRef.current &&
        !isEvaluatingRef.current &&
        !predicting &&
        !isRecordingSign
      ) {
        startAttempt()
      }
    }, 1000)

    return () => {
      if (autoLoopTimerRef.current) clearInterval(autoLoopTimerRef.current)
    }
  }, [cameraActive, autoDetect, targetSign, predicting, isRecordingSign, startAttempt])

  // 9. Camera Lifecycle: Starts automatically on mount
  const startCamera = async () => {
    setCameraError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        // 4:3 like the ASL Citizen training videos. A square request (640x640) cropped the
        // picture and distorted the landmarks: 39% vs 57% accuracy on the same test clips.
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      setCameraActive(true)
    } catch (err) {
      setCameraError('Camera access required. Please click "Start Camera" or allow camera permission in browser.')
    }
  }

  const stopCamera = () => {
    cancelCountdown()
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    if (videoRef.current) videoRef.current.srcObject = null
    setCameraActive(false)
    trackedHandsRef.current = []
  }

  // Auto-start camera when page opens
  useEffect(() => {
    startCamera()
    return () => {
      stopCamera()
      if ('speechSynthesis' in window) window.speechSynthesis.cancel()
    }
  }, [])

  const targetMeta = catalog.find((s) => s.id === targetSign) || SIGNS.find((s) => s.id === targetSign)
  const clipCount = guide?.reference_clips || 0
  const clipSrc = targetSign && clipCount > 0
    ? `${backendUrl}/api/reference_video/${encodeURIComponent(targetSign)}?index=${clipIndex}`
    : ''
  const busy = countdown !== null || isRecordingSign || predicting

  return (
    <main className="practice-page animate-fade-in">
      <div className="container" style={{ maxWidth: '860px', margin: '0 auto' }}>
        {/* Navigation & Title */}
        <div className="practice-header">
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '4px' }}>
              <span style={{ fontSize: '1.4rem' }}>👩‍🏫</span>
              <h1>AI Sign Language Teacher</h1>
            </div>
            <p>
              Practise one sign at a time: choose it, watch a real signer, then sign it to your camera and get feedback.
            </p>
          </div>

          <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
            <Link to="/translator" className="btn btn-outline" style={{ fontSize: '0.85rem', fontWeight: 700 }}>
              🔄 Switch to Live Translator
            </Link>
          </div>
        </div>

        {/* Backend Status Warning */}
        {backendOnline === false && (
          <div className="alert alert-danger animate-fade-in-up" style={{ marginBottom: 'var(--space-4)' }}>
            <span>⚠️</span>
            <div>
              <strong>AI Backend is offline:</strong>
              <code style={{ marginLeft: 8 }}>
                cd C:\asl_citizen_download &amp;&amp; .\venv\Scripts\python.exe -m uvicorn backend.main:app --port 8001
              </code>
            </div>
          </div>
        )}

        <div className="lesson-step" style={{ marginBottom: 'var(--space-6)' }}>
          <div className="mode-switch" role="group" aria-label="Practise one sign or a sentence">
            <button type="button" aria-pressed={practiceMode === 'single'}
              onClick={() => {
                setPracticeMode('single'); setSentenceCountdown(null)
                setTeacherMessage(targetSign
                  ? `Watch how ${targetSign} is signed, then press Record when you're ready.`
                  : 'Choose a sign to practise. I will show you how it is done first.')
              }}>
              One sign
            </button>
            <button type="button" aria-pressed={practiceMode === 'sentence'}
              onClick={() => {
                cancelCountdown(); setAutoDetect(false); setPracticeMode('sentence')
                setIsSuccess(false)
                setTeacherMessage('Choose a sentence, watch it, then sign it with a short pause between signs.')
              }}>
              Sentence
            </button>
          </div>
        </div>

        <div className={`practice-flow mode-${practiceMode}`}>
        {practiceMode === 'sentence' && (
          <SentencePractice
            backendUrl={backendUrl}
            backendOnline={backendOnline}
            streamRef={streamRef}
            cameraVideoRef={videoRef}
            cameraActive={cameraActive}
            catalog={catalog}
            speak={(text) => { setTeacherMessage(text); speakTeacherFeedback(text) }}
            onCountdown={setSentenceCountdown}
          />
        )}

        {practiceMode === 'single' && (<>
        {/* Step 1: choose the sign to practise */}
        <section className="lesson-step" aria-labelledby="step-choose">
          <h2 id="step-choose" className="lesson-step-title">
            <span className="lesson-step-num" aria-hidden="true">1</span>
            Choose a sign
          </h2>
          <div className="sign-picker" role="group" aria-label="Signs you can practise">
            {catalog.map((s) => (
              <button
                key={s.id}
                type="button"
                className={`sign-pick ${targetSign === s.id ? 'is-selected' : ''}`}
                aria-pressed={targetSign === s.id}
                onClick={() => selectTarget(s.id)}
              >
                {signLabel(s.id)}
              </button>
            ))}
          </div>
        </section>

        {/* Step 2: watch how it is done */}
        <section className="lesson-step" aria-labelledby="step-watch">
          <h2 id="step-watch" className="lesson-step-title">
            <span className="lesson-step-num" aria-hidden="true">2</span>
            {targetSign ? <>Watch how to sign <strong className="lesson-target">{signLabel(targetSign)}</strong></> : 'Watch how it is done'}
          </h2>

          {!targetSign ? (
            <p className="sign-guide-empty">
              Pick a sign above. You will see a signer from the ASL Citizen dataset perform it, with where to put your
              hand, which handshape to use and how to move.
            </p>
          ) : (
            <div className="sign-guide">
              <div className="sign-guide-media">
                {clipSrc && !clipError ? (
                  <video
                    key={clipSrc}
                    ref={refVideoRef}
                    className={`sign-guide-video ${clipMirror ? 'is-mirrored' : ''}`}
                    src={clipSrc}
                    autoPlay
                    loop
                    muted
                    playsInline
                    aria-label={`A signer from the ASL Citizen dataset signing ${targetSign}`}
                    onLoadedMetadata={(e) => { e.currentTarget.playbackRate = clipSlow ? 0.5 : 1 }}
                    onError={() => setClipError(true)}
                  />
                ) : (
                  <div className="sign-guide-video-fallback">
                    {guide || guideError || backendOnline === false
                      ? 'The example clip is not available right now. Use the written steps.'
                      : 'Loading example…'}
                  </div>
                )}

                {clipSrc && !clipError && (
                  <div className="sign-guide-controls">
                    <button
                      type="button"
                      className="guide-toggle"
                      aria-pressed={clipSlow}
                      onClick={() => setClipSlow((v) => !v)}
                    >
                      Slow motion
                    </button>
                    <button
                      type="button"
                      className="guide-toggle"
                      aria-pressed={clipMirror}
                      onClick={() => setClipMirror((v) => !v)}
                      title="Flip the clip so it moves like a mirror"
                    >
                      Mirror
                    </button>
                    {clipCount > 1 && (
                      <button
                        type="button"
                        className="guide-toggle"
                        onClick={() => setClipIndex((i) => (i + 1) % clipCount)}
                      >
                        Another signer
                        <span className="guide-toggle-count">{(clipIndex % clipCount) + 1}/{clipCount}</span>
                      </button>
                    )}
                  </div>
                )}
              </div>

              <div className="sign-guide-text">
                {guide && !guide.where ? (
                  <>
                    <p className="sign-guide-summary">
                      Written steps aren't available for {targetSign} yet. Copy the signer in the example:
                      use Slow motion and Another signer to see it from several people.
                    </p>
                    <ReliabilityNote sign={targetSign} reliability={guide.reliability} />
                  </>
                ) : guide ? (
                  <>
                    <dl className="sign-guide-facts">
                      <div>
                        <dt>Hands</dt>
                        <dd>{guide.hands === 2 ? 'Both hands' : 'One hand (your dominant hand)'}</dd>
                      </div>
                      <div>
                        <dt>Where</dt>
                        <dd>{guide.where}</dd>
                      </div>
                      <div>
                        <dt>Handshape</dt>
                        <dd>{guide.handshape}</dd>
                      </div>
                      <div>
                        <dt>Movement</dt>
                        <dd>{guide.movement}</dd>
                      </div>
                    </dl>
                    {guide.tips?.length > 0 && (
                      <ul className="sign-guide-tips">
                        {guide.tips.map((tip) => <li key={tip}>{tip}</li>)}
                      </ul>
                    )}
                    <ReliabilityNote sign={targetSign} reliability={guide.reliability} />
                  </>
                ) : (
                  <p className="sign-guide-summary">
                    {targetMeta?.desc}
                    {!guideError && backendOnline !== false && <span className="sign-guide-loading"> Loading full steps…</span>}
                  </p>
                )}
              </div>
            </div>
          )}
        </section>

        {/* Step 3: the learner's turn */}
        <section className="lesson-step lesson-step-camera" aria-labelledby="step-try">
          <h2 id="step-try" className="lesson-step-title">
            <span className="lesson-step-num" aria-hidden="true">3</span>
            Your turn
          </h2>
        </section>
        </>)}

        {/* =========================================================
           EXACT CAMERA LAYOUT:
           One Large Square Camera Area with 3D Teacher Avatar PiP
           Overlaid Inside the Bottom-Right Corner
           ========================================================= */}
        <div className="teacher-stage-wrapper">
          <div className="teacher-square-viewport">
            {/* Live Camera Video (Fills the Square) */}
            <video ref={videoRef} autoPlay playsInline muted className="teacher-camera-video" />

            {/* MediaPipe Neon Landmarks Canvas (Overlaid Directly on the Camera) */}
            <canvas ref={canvasRef} className="teacher-camera-canvas" />

            {/* 3-2-1 countdown before recording */}
            {cameraActive && countdown !== null && practiceMode === 'single' && (
              <div className="attempt-countdown" aria-hidden="true">
                <span key={countdown} className="attempt-countdown-num">{countdown}</span>
                <span className="attempt-countdown-label">Get ready to sign {targetSign}</span>
              </div>
            )}
            {cameraActive && sentenceCountdown !== null && practiceMode === 'sentence' && (
              <div className="attempt-countdown" aria-hidden="true">
                <span key={sentenceCountdown} className="attempt-countdown-num">{sentenceCountdown}</span>
                <span className="attempt-countdown-label">Get ready to sign the sentence</span>
              </div>
            )}
            <div className="sr-only" role="status" aria-live="assertive">
              {countdown !== null ? `${countdown}` : isRecordingSign ? `Recording. Sign ${targetSign} now.` : ''}
            </div>

            {/* Idle Overlay if Camera is Stopped */}
            {!cameraActive && (
              <div className="teacher-camera-idle">
                <span style={{ fontSize: '3.5rem', marginBottom: '12px' }}>📷</span>
                <p style={{ fontWeight: 700, fontSize: '1.1rem', marginBottom: '8px' }}>
                  Webcam Starting Automatically...
                </p>
                <p style={{ fontSize: '0.85rem', color: 'rgba(255,255,255,0.7)', maxWidth: '320px', marginBottom: '16px' }}>
                  Please grant camera permission to begin your interactive sign language lesson.
                </p>
                <button className="btn btn-primary" onClick={startCamera}>
                  Start Camera
                </button>
              </div>
            )}

            {/* Camera Top HUD */}
            {cameraActive && (
              <div className="camera-hud-top">
                <div className="hud-badge">
                  <span className="rec-dot" /> LIVE 35 FPS
                </div>

                {isRecordingSign && (
                  <div className="hud-badge" style={{ background: '#b91c1c', borderColor: '#f87171' }}>
                    Recording {targetSign} ({recordingProgress}%)
                  </div>
                )}

                {!isRecordingSign && !evaluationResult && targetSign && (
                  <div className="hud-badge">Practising: {targetSign}</div>
                )}

                {!busy && evaluationResult && (
                  <div className={`hud-badge hud-verdict verdict-${evaluationResult.verdict}`}>
                    {VERDICT_BADGE[evaluationResult.verdict] || 'Try again'}
                  </div>
                )}
              </div>
            )}

            {/* Interactive Speech Bubble Feedback (Matching User Reference Image) */}
            {cameraActive && (
              <div className={`teacher-speech-bubble ${isSuccess ? 'bubble-success' : 'bubble-corrective'}`}>
                <div className="speech-bubble-header">
                  <div className={`speech-status-pill ${isSuccess ? 'pill-success' : 'pill-corrective'}`}>
                    <span>{isSuccess ? '✅' : '💡'}</span>
                    <span>{isSuccess ? 'Excellent!' : 'Teacher Guidance'}</span>
                  </div>
                  {isSpeaking && (
                    <span style={{ fontSize: '0.75rem', color: '#10b981', fontWeight: 800 }}>
                      🗣️ Speaking...
                    </span>
                  )}
                </div>
                <div className="speech-bubble-msg">
                  {teacherMessage}
                </div>
              </div>
            )}

            {/* SMALL 3D Human Avatar Window (Overlaid in Bottom-Right Corner INSIDE Camera) */}
            <div className="avatar-pip-overlay">
              <AvatarViewer
                isSuccess={isSuccess}
                isSpeaking={isSpeaking}
                feedbackText={teacherMessage}
                avatarModel={selectedAvatar}
              />
            </div>
          </div>

          {/* Under-Camera Controls Bar */}
          <div className="teacher-controls-bar">
            <button
              className="btn btn-outline"
              onClick={cameraActive ? stopCamera : startCamera}
              style={{ fontWeight: 700 }}
            >
              {cameraActive ? '⏹ Pause Camera' : '▶ Start Camera'}
            </button>

            {practiceMode === 'sentence' ? null : countdown !== null ? (
              <button type="button" className="teacher-action-btn is-cancel" onClick={cancelCountdown}>
                Cancel ({countdown})
              </button>
            ) : (
              <button
                type="button"
                className="teacher-action-btn"
                onClick={startAttempt}
                disabled={!cameraActive || !targetSign || busy}
              >
                {!targetSign
                  ? 'Choose a sign first'
                  : !cameraActive
                  ? 'Start the camera to record'
                  : isRecordingSign
                  ? `Recording… ${recordingProgress}%`
                  : predicting
                  ? 'Checking your sign…'
                  : `Record my ${targetSign}`}
              </button>
            )}
          </div>

          <p className="camera-framing-tip">
            Sit back so the camera shows you from your head to your waist, and sign at chest height.
          </p>

          {cameraError && (
            <div className="alert alert-danger" style={{ width: '100%', maxWidth: '660px', marginTop: '10px' }}>
              {cameraError}
            </div>
          )}

          {/* Result of the last attempt, graded against the chosen sign */}
          <div className="attempt-result-region" role="status" aria-live="polite">
            {practiceMode === 'single' && evaluationResult && (
              <article className={`attempt-result verdict-${evaluationResult.verdict}`}>
                <h3 className="attempt-result-title">{verdictHeadline(evaluationResult)}</h3>
                {evaluationResult.speechText && ['unclear', 'no_hands', 'still', 'error'].includes(evaluationResult.verdict) && (
                  <p className="attempt-result-msg">{evaluationResult.speechText}</p>
                )}

                {evaluationResult.alternatives.length > 0 && (
                  <div className="attempt-guesses">
                    <h4 className="attempt-subhead">The AI's top guesses</h4>
                    <ol className="guess-list">
                      {evaluationResult.alternatives.map(([name, p]) => (
                        <li key={name} className={`guess-row ${name === evaluationResult.target ? 'is-target' : ''}`}>
                          <span className="guess-name">
                            {name}
                            {name === evaluationResult.target && <span className="guess-tag">your sign</span>}
                          </span>
                          <span className="guess-bar" aria-hidden="true">
                            <span className="guess-bar-fill" style={{ width: pct(p) }} />
                          </span>
                          <span className="guess-pct">{pct(p)}</span>
                        </li>
                      ))}
                    </ol>
                    {evaluationResult.targetRank > 3 && evaluationResult.targetProb !== null && (
                      <p className="guess-footnote">
                        {evaluationResult.target} was not in the top three ({pct(evaluationResult.targetProb)}).
                      </p>
                    )}
                  </div>
                )}

                {evaluationResult.verdict !== 'match' && evaluationResult.hints.length > 0 && (
                  <div className="attempt-hints">
                    <h4 className="attempt-subhead">Things to check</h4>
                    <ul>
                      {evaluationResult.hints.map((h) => <li key={h}>{h}</li>)}
                    </ul>
                  </div>
                )}

                <LookalikeTip hint={evaluationResult.lookalikeHint} />
                {evaluationResult.framingHint && (
                  <p className="reliability-note level-low" role="alert">{evaluationResult.framingHint}</p>
                )}
                <ReliabilityNote sign={evaluationResult.target} reliability={evaluationResult.reliability} />

                <div className="attempt-actions">
                  <button
                    type="button"
                    className="attempt-btn attempt-btn-primary"
                    onClick={startAttempt}
                    disabled={!cameraActive || busy}
                  >
                    Try {evaluationResult.target} again
                  </button>
                  {evaluationResult.verdict !== 'match' && (
                    <button
                      type="button"
                      className="attempt-btn"
                      onClick={() => document.getElementById('step-watch')?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
                    >
                      Watch the example
                    </button>
                  )}
                </div>
              </article>
            )}
          </div>

          {/* Secondary Controls: HUD Toggles & Avatar Switcher */}
          <div className="teacher-options-row">
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              {practiceMode === 'single' && (
              <button
                className={`option-chip ${autoDetect ? 'active' : ''}`}
                onClick={() => setAutoDetect(!autoDetect)}
                title="Automatically analyzes signs whenever hands are moving"
              >
                <span>{autoDetect ? '🟢' : '⚪'}</span> Auto-Detect: {autoDetect ? 'ON' : 'OFF'}
              </button>
              )}

              <button
                className={`option-chip ${voiceEnabled ? 'active' : ''}`}
                onClick={() => setVoiceEnabled(!voiceEnabled)}
                title="Avatar speaks feedback through Web Speech synthesis"
              >
                <span>{voiceEnabled ? '🔊' : '🔇'}</span> Spoken Feedback: {voiceEnabled ? 'ON' : 'OFF'}
              </button>

              <button
                className={`option-chip ${showSkeleton ? 'active' : ''}`}
                onClick={() => setShowSkeleton(!showSkeleton)}
                title="Overlay MediaPipe neon skeleton directly on camera"
              >
                <span>{showSkeleton ? '🖐️' : '⚪'}</span> Hand Landmarks: {showSkeleton ? 'ON' : 'OFF'}
              </button>
            </div>

            {/* Avatar Character Switcher */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <span style={{ fontSize: '0.80rem', color: 'var(--color-text-muted)' }}>Avatar:</span>
              <select
                value={selectedAvatar}
                onChange={(e) => setSelectedAvatar(e.target.value)}
                style={{
                  background: 'var(--color-surface)',
                  color: 'var(--color-text)',
                  border: '1px solid var(--color-border)',
                  borderRadius: '10px',
                  padding: '4px 8px',
                  fontSize: '0.80rem',
                  fontWeight: 600,
                  cursor: 'pointer',
                }}
              >
                {AVATAR_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

        </div>
        </div>
      </div>
    </main>
  )
}
