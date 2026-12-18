// LearnPage.jsx – 25 real ASL signs organized by category
// All English. No login required. Progress saved in localStorage.
import React, { useState } from 'react'
import { Link } from 'react-router-dom'
import './LearnPage.css'

import { SIGNS as SIGNS_25, DEFAULT_BACKEND, signLabel } from '../lib/signs25.js'
import { useSignCatalog } from '../lib/signbridgeApi.js'

// The original 25 signs now live in lib/signs25.js; re-exported here so existing imports work.
// The page itself lists every sign the loaded model supports (25 or 100).
export const SIGNS = SIGNS_25


function getProgress() {
  try {
    return JSON.parse(localStorage.getItem('sb_progress') || '{}')
  } catch { return {} }
}

export default function LearnPage() {
  const [cat, setCat] = useState('All')
  const progress = getProgress()
  const { catalog, offline } = useSignCatalog(DEFAULT_BACKEND)
  const CATEGORIES = ['All', ...Array.from(new Set(catalog.map(s => s.category)))]

  const filtered = cat === 'All' ? catalog : catalog.filter(s => s.category === cat)
  const done = catalog.filter(s => progress[s.id]?.practiced).length

  return (
    <main className="learn-page page-wrapper">
      <div className="container">
        <div className="learn-header animate-fade-in-up">
          <h1>ASL Learning Dashboard 📚</h1>
          <p>{catalog.length} American Sign Language signs from the ASL Citizen dataset. Click any sign to practice with your webcam.</p>
          {offline && (
            <p className="catalog-offline-note" role="status">
              The AI service isn't running, so only the original 25 signs are listed. The full list appears as soon as it starts.
            </p>
          )}
        </div>

        {/* Stats */}
        <div className="learn-stats stagger-children">
          {[
            { icon:'🏅', num: done,                       label:'Signs Practiced' },
            { icon:'📚', num: catalog.length,               label:'Total Signs' },
            { icon:'🎯', num: Math.round(done/catalog.length*100)+'%', label:'Coverage' },
            { icon:'🔥', num: parseInt(localStorage.getItem('sb_streak')||'0'), label:'Day Streak' },
          ].map(s => (
            <div key={s.label} className="stat-card animate-fade-in-up">
              <span className="stat-icon">{s.icon}</span>
              <div className="stat-num">{s.num}</div>
              <div className="stat-label">{s.label}</div>
            </div>
          ))}
        </div>

        {/* Category filter */}
        <div className="cat-tabs">
          {CATEGORIES.map(c => (
            <button
              key={c}
              className={'cat-tab' + (cat === c ? ' active' : '')}
              onClick={() => setCat(c)}
            >
              {c}
            </button>
          ))}
        </div>

        {/* Sign cards */}
        <div className="sign-grid stagger-children">
          {filtered.map(sign => {
            const p = progress[sign.id]
            const practiced = p?.practiced
            const acc = p?.bestAcc ? Math.round(p.bestAcc * 100) + '%' : '—'
            return (
              <div key={sign.id} className={'sign-card animate-fade-in-up' + (practiced ? ' done' : '')}>
                <div className="sign-card-top" style={{ background: sign.color + '18' }}>
                  <span className="sign-emoji">{sign.icon || sign.id.charAt(0)}</span>
                  {practiced && <span className="sign-done-badge">✓ Practiced</span>}
                </div>
                <div className="sign-card-body">
                  <h3 className="sign-name">{signLabel(sign.id)}</h3>
                  <p className="sign-category" style={{ color: sign.color }}>{sign.category}</p>
                  <p className="sign-desc">{sign.desc || 'Learn it from real signers in the ASL Citizen dataset.'}</p>
                  {practiced && (
                    <p className="sign-acc">Best accuracy: <strong>{acc}</strong></p>
                  )}
                </div>
                <Link
                  to={`/practice/${sign.id}`}
                  className="btn btn-sm sign-practice-btn"
                  style={{ background: sign.color, color: '#fff', width: '100%', justifyContent: 'center' }}
                >
                  {practiced ? 'Practice Again →' : 'Start Practice →'}
                </Link>
              </div>
            )
          })}
        </div>

        <div className="learn-note">
          <div className="alert alert-info">
            <span>ℹ️</span>
            <div>
              <strong>Data source:</strong> ASL Citizen dataset — Desai et al., "ASL Citizen: A Community-Sourced Dataset for
              Advancing Isolated Sign Language Recognition," 2023 (arXiv:2304.05934). Used for non-commercial research only.
            </div>
          </div>
        </div>
      </div>
    </main>
  )
}
