// SentencePractice.jsx - Teacher Mode, sentence practice.
// Choose a practice sentence -> watch real dataset signers perform each sign in order ->
// sign the whole sentence -> per-sign feedback from the continuous recogniser, aligned with
// the target (match / close / wrong / missing / out of order, plus extra signs).
import React, { useEffect, useRef, useState } from 'react'
import { useSentenceRecorder, MAX_SENTENCE_SECONDS, pct } from '../lib/signbridgeApi.js'
import { signLabel } from '../lib/signs25.js'
import './SentencePractice.css'

const VERDICT_LABEL = { match: 'Excellent', close: 'Good', wrong: 'Not a match', missing: 'Missing' }

function itemDetail(it) {
  if (it.verdict === 'missing') {
    return it.out_of_order ? `Signed in a different position.` : `No sign was found here.`
  }
  if (it.verdict === 'match') return `The AI saw ${it.target} (${pct(it.confidence)}).`
  const saw = it.performed ? `${it.performed} (${pct(it.confidence)})` : 'an unclear sign'
  const rank = (it.top_predictions || []).findIndex(([n]) => n === it.target)
  const also = rank > 0 ? ` ${it.target} was its ${['', 'second', 'third'][rank]} guess.` : ''
  return `The AI saw ${saw}.${also}${it.out_of_order ? ' You may have signed it in a different position.' : ''}`
}

export default function SentencePractice({ backendUrl, backendOnline, streamRef, cameraVideoRef, cameraActive, catalog, speak, onCountdown }) {
  const [sentences, setSentences] = useState([])
  const [chosen, setChosen] = useState(null)
  const [playIndex, setPlayIndex] = useState(0)
  const [slow, setSlow] = useState(false)
  const [countdown, setCountdown] = useState(null)
  const [result, setResult] = useState(null)
  const videoRef = useRef(null)
  const countdownTimer = useRef(null)
  const recorder = useSentenceRecorder({ streamRef, backendUrl, videoRef: cameraVideoRef })
  const reliability = Object.fromEntries(catalog.map((s) => [s.id, s.reliability]))

  useEffect(() => {
    if (!backendOnline) return
    let cancelled = false
    fetch(`${backendUrl}/api/practice_sentences`, { signal: AbortSignal.timeout(4000) })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((d) => {
        if (cancelled) return
        setSentences(d.sentences || [])
        setChosen((c) => c || (d.sentences && d.sentences[0]) || null)
      })
      .catch(() => {})
    return () => { cancelled = true }
  }, [backendUrl, backendOnline])

  useEffect(() => { setPlayIndex(0); setResult(null) }, [chosen])
  useEffect(() => { if (videoRef.current) videoRef.current.playbackRate = slow ? 0.5 : 1 }, [slow, playIndex, chosen])
  useEffect(() => () => { if (countdownTimer.current) clearTimeout(countdownTimer.current); onCountdown?.(null) }, []) // eslint-disable-line

  const signs = chosen?.signs || []
  const current = signs[playIndex]
  const weak = signs.filter((s) => reliability[s]?.level === 'low')

  const begin = () => {
    if (!chosen || !cameraActive) return
    setResult(null)
    const tick = (n) => {
      if (n === 0) {
        setCountdown(null); onCountdown?.(null)
        recorder.start({
          target: signs,
          onResult: (data) => {
            setResult(data)
            const a = data?.alignment
            if (a && speak) {
              speak(a.all_correct
                ? `Excellent. All ${a.total} signs were clear.`
                : a.all_recognized
                ? `Good. All ${a.total} signs were recognizable.`
                : `${a.recognized ?? a.matched} of ${a.total} signs recognized.`)
            }
          },
        })
        return
      }
      setCountdown(n); onCountdown?.(n)
      countdownTimer.current = setTimeout(() => tick(n - 1), 1000)
    }
    tick(2)
  }

  const cancelCountdown = () => {
    if (countdownTimer.current) clearTimeout(countdownTimer.current)
    setCountdown(null); onCountdown?.(null)
  }

  const a = result?.alignment

  // Rendered as a fragment: the parent places the shared camera between the "before"
  // sections (choose, watch) and the "after" section (your turn) with CSS order.
  return (
    <>
      {/* 1. Choose */}
      <section className="lesson-step sp-before" aria-labelledby="sp-choose">
        <h2 id="sp-choose" className="lesson-step-title">
          <span className="lesson-step-num" aria-hidden="true">1</span>
          Choose a sentence
        </h2>
        {sentences.length === 0 ? (
          <p className="sign-guide-empty">
            {backendOnline === false
              ? 'The AI service is not running, so practice sentences cannot be loaded.'
              : 'Loading practice sentences…'}
          </p>
        ) : (
          <div className="sp-sentence-list" role="group" aria-label="Practice sentences">
            {sentences.map((s) => {
              const key = s.signs.join(' ')
              const selected = chosen && chosen.signs.join(' ') === key
              return (
                <button key={key} type="button" className={`sp-sentence ${selected ? 'is-selected' : ''}`}
                  aria-pressed={selected} onClick={() => setChosen(s)}>
                  <span className="sp-sentence-gloss">{key}</span>
                  <span className="sp-sentence-text">{s.text}</span>
                </button>
              )
            })}
          </div>
        )}
      </section>

      {/* 2. Watch */}
      {chosen && (
        <section className="lesson-step sp-before" aria-labelledby="sp-watch">
          <h2 id="sp-watch" className="lesson-step-title">
            <span className="lesson-step-num" aria-hidden="true">2</span>
            Watch the sentence, one sign at a time
          </h2>
          <div className="sign-guide sp-watch">
            <div className="sign-guide-media">
              <video
                key={`${current}-${playIndex}`}
                ref={videoRef}
                className="sign-guide-video"
                src={`${backendUrl}/api/reference_video/${encodeURIComponent(current)}?index=0`}
                autoPlay muted playsInline
                aria-label={`A signer from the ASL Citizen dataset signing ${current}`}
                onLoadedMetadata={(e) => { e.currentTarget.playbackRate = slow ? 0.5 : 1 }}
                onEnded={() => setPlayIndex((i) => (i + 1) % signs.length)}
              />
              <div className="sign-guide-controls">
                <button type="button" className="guide-toggle" aria-pressed={slow} onClick={() => setSlow((v) => !v)}>
                  Slow motion
                </button>
                <button type="button" className="guide-toggle" onClick={() => setPlayIndex(0)}>
                  Play from the start
                </button>
              </div>
            </div>
            <div className="sign-guide-text">
              <ol className="sp-steps">
                {signs.map((s, i) => (
                  <li key={`${s}-${i}`}>
                    <button type="button" className={`sp-step ${i === playIndex ? 'is-playing' : ''}`}
                      onClick={() => setPlayIndex(i)} aria-current={i === playIndex ? 'step' : undefined}>
                      <span className="sp-step-num">{i + 1}</span>
                      <span className="sp-step-sign">{s}</span>
                      {reliability[s]?.level === 'low' && <span className="sp-step-flag">AI often wrong</span>}
                    </button>
                  </li>
                ))}
              </ol>
              <p className="sp-howto">
                Sign the words in this order. After each sign, lower your hands briefly so the AI can
                tell where one sign ends and the next begins.
              </p>
              {weak.length > 0 && (
                <p className="reliability-note level-low">
                  The AI often gets {weak.join(' and ')} wrong, so a miss on {weak.length === 1 ? 'it' : 'them'} may
                  not be your mistake.
                </p>
              )}
            </div>
          </div>
        </section>
      )}

      {/* 3. Your turn */}
      {chosen && (
        <section className="lesson-step sp-after" aria-labelledby="sp-try">
          <h2 id="sp-try" className="lesson-step-title">
            <span className="lesson-step-num" aria-hidden="true">3</span>
            Your turn: sign the whole sentence
          </h2>
          <div className="sp-controls">
            {countdown !== null ? (
              <button type="button" className="teacher-action-btn is-cancel" onClick={cancelCountdown}>
                Cancel ({countdown})
              </button>
            ) : recorder.state === 'recording' ? (
              <button type="button" className="teacher-action-btn sp-stop" onClick={() => recorder.stop()}>
                Stop and check ({Math.floor(recorder.elapsed)}s of {MAX_SENTENCE_SECONDS}s)
              </button>
            ) : (
              <button type="button" className="teacher-action-btn" onClick={begin}
                disabled={!cameraActive || recorder.state === 'analysing'}>
                {!cameraActive ? 'Start the camera to record'
                  : recorder.state === 'analysing' ? 'Checking each sign…'
                  : result ? 'Try the sentence again' : 'Record the sentence'}
              </button>
            )}
          </div>
          {recorder.error && <p className="reliability-note level-low" role="alert">{recorder.error}</p>}
          <div className="sr-only" role="status" aria-live="assertive">
            {countdown !== null ? `${countdown}` : recorder.state === 'recording' ? 'Recording. Sign the sentence now.' : ''}
          </div>

          <div className="attempt-result-region" role="status" aria-live="polite">
            {result && (
              <article className={`attempt-result ${a?.all_correct ? 'verdict-match' : a?.all_recognized ? 'verdict-close' : 'verdict-different'}`}>
                {(result.warnings || []).map((w) => (
                  <p key={w} className="reliability-note level-low" style={{ marginTop: 0, marginBottom: 'var(--space-3)' }}>{w}</p>
                ))}
                {!a || (result.segments || []).length === 0 ? (
                  <>
                    <h3 className="attempt-result-title">No signs were found</h3>
                    <p className="attempt-result-msg">
                      Keep your hands, face and shoulders in view, and lower your hands briefly between signs.
                    </p>
                  </>
                ) : (
                  <>
                    <h3 className="attempt-result-title">
                      {a.all_correct
                        ? `Excellent: all ${a.total} signs were clear`
                        : a.all_recognized
                        ? `Good: all ${a.total} signs were recognizable`
                        : `${a.recognized ?? a.matched} of ${a.total} signs recognized`}
                    </h3>
                    <p className="attempt-result-msg">
                      The AI found {result.segments.length} {result.segments.length === 1 ? 'sign' : 'signs'}:{' '}
                      <strong>{result.gloss}</strong>
                    </p>
                    <ol className="sp-result-list">
                      {a.items.map((it, i) => (
                        <li key={i} className={`sp-result-row verdict-${it.verdict}`}>
                          <span className="sp-result-target">{signLabel(it.target)}</span>
                          <span className={`sp-badge badge-${it.verdict}`}>{VERDICT_LABEL[it.verdict]}</span>
                          <span className="sp-result-detail">{itemDetail(it)}</span>
                        </li>
                      ))}
                    </ol>
                    {a.extra.length > 0 && (
                      <p className="attempt-result-msg">
                        Extra {a.extra.length === 1 ? 'sign' : 'signs'} not in the sentence:{' '}
                        {a.extra.map((e) => e.performed || 'unclear').join(', ')}.
                      </p>
                    )}
                  </>
                )}
                <div className="attempt-actions">
                  <button type="button" className="attempt-btn attempt-btn-primary" onClick={begin}
                    disabled={!cameraActive || recorder.state !== 'idle' || countdown !== null}>
                    Try the sentence again
                  </button>
                  <button type="button" className="attempt-btn"
                    onClick={() => { setPlayIndex(0); document.getElementById('sp-watch')?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }}>
                    Watch it again
                  </button>
                </div>
              </article>
            )}
          </div>
        </section>
      )}
    </>
  )
}
