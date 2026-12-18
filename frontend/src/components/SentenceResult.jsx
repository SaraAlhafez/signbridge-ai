// SentenceResult.jsx - shows the result of continuous (multi-sign) recognition:
// the English text (built only from the signs recognised), then each sign in the
// order performed with its confidence. Unclear segments are shown, never guessed.
import React from 'react'
import { pct } from '../lib/signbridgeApi.js'
import { signLabel } from '../lib/signs25.js'
import './SentenceResult.css'

export default function SentenceResult({ result, onSpeak }) {
  if (!result) return null
  const segments = result.segments || []

  const warnings = (result.warnings || []).map((w) => (
    <p key={w} className="reliability-note level-low">{w}</p>
  ))

  if (segments.length === 0) {
    return (
      <div className="sentence-result is-empty" role="status">
        {warnings}
        <p className="sentence-result-title">No signs found</p>
        <p className="sentence-result-hint">
          Keep your hands, face and shoulders in view, and lower your hands briefly between signs.
        </p>
      </div>
    )
  }

  const unclear = segments.filter((s) => !s.sign).length
  return (
    <div className="sentence-result" role="status" aria-live="polite">
      {warnings}
      <p className="sentence-kind">
        {result.kind === 'sentence' ? `Sentence: ${segments.length} signs` : 'Single sign'}
      </p>
      <p className="sentence-text">{result.sentence}</p>
      {onSpeak && (
        <button type="button" className="sentence-speak" onClick={() => onSpeak(result.sentence)}>
          Speak
        </button>
      )}

      <ol className="sentence-signs" aria-label="Signs recognised, in order">
        {segments.map((s, i) => (
          <li key={i} className={`sentence-sign ${s.sign ? '' : 'is-unclear'}`}>
            <span className="sentence-sign-order">{i + 1}</span>
            <span className="sentence-sign-name">{signLabel(s.sign) || 'Unclear'}</span>
            <span className="sentence-sign-meter" aria-hidden="true">
              <span style={{ width: pct(s.confidence) }} />
            </span>
            <span className="sentence-sign-pct">{pct(s.confidence)}</span>
            {!s.sign && s.top_predictions?.length > 0 && (
              <span className="sentence-sign-alts">
                Closest: {s.top_predictions.map(([n, p]) => `${n} ${pct(p)}`).join(', ')}
              </span>
            )}
          </li>
        ))}
      </ol>

      {unclear > 0 && (
        <p className="sentence-result-hint">
          {unclear === 1 ? 'One sign was' : `${unclear} signs were`} too unclear to name, so
          {unclear === 1 ? ' it is' : ' they are'} left out of the text. Try signing
          {unclear === 1 ? ' it' : ' them'} a little slower.
        </p>
      )}
      <p className="sentence-note">
        The text uses only the signs recognised, in ASL order, so it can read differently from
        spoken English.
      </p>
    </div>
  )
}
