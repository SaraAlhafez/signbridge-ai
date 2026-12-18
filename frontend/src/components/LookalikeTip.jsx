// LookalikeTip.jsx - "These two signs look alike" tip, shown when the AI's answer involved a
// sign pair it is known to mix up (e.g. FATHER / MOTHER). The text comes from the backend
// (models_robust/lookalikes.json): "FATHER: open hand, thumb taps your forehead. MOTHER: ..."
import React from 'react'
import './LookalikeTip.css'

const PART = /([A-Z][A-Z ]*[A-Z]): (.+?)(?=\. [A-Z][A-Z ]*[A-Z]: |\.?$)/g

export default function LookalikeTip({ hint, className = '' }) {
  if (!hint) return null
  const parts = [...hint.matchAll(PART)].map((m) => [m[1], m[2]])
  return (
    <div className={`lookalike-tip ${className}`}>
      <p className="lookalike-title">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2"
          strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M9 18h6" /><path d="M10 22h4" />
          <path d="M12 2a7 7 0 0 0-4 12.7V17h8v-2.3A7 7 0 0 0 12 2Z" />
        </svg>
        These signs look alike
      </p>
      {parts.length >= 2 ? (
        <ul>
          {parts.map(([sign, how]) => (
            <li key={sign}><strong>{sign}</strong><span>{how}</span></li>
          ))}
        </ul>
      ) : (
        <p className="lookalike-text">{hint}</p>
      )}
    </div>
  )
}
