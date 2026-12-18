// ProgressPage.jsx – Show learning progress from localStorage
import React, { useState, useEffect } from 'react'
import { Link } from 'react-router-dom'
import { DEFAULT_BACKEND, signLabel } from '../lib/signs25.js'
import { useSignCatalog } from '../lib/signbridgeApi.js'
import './ProgressPage.css'

function getProgress() {
  try { return JSON.parse(localStorage.getItem('sb_progress') || '{}') }
  catch { return {} }
}

export default function ProgressPage() {
  const [progress, setProgress] = useState(getProgress)
  const [streak]  = useState(() => parseInt(localStorage.getItem('sb_streak') || '0'))
  const [, forceUpdate] = useState(0)
  const { catalog: SIGNS } = useSignCatalog(DEFAULT_BACKEND)

  // Reload when user navigates back here
  useEffect(() => { setProgress(getProgress()) }, [])

  const practiced = SIGNS.filter(s => progress[s.id]?.practiced)
  const totalAttempts = Object.values(progress).reduce((a, v) => a + (v.attempts || 0), 0)
  const totalCorrect  = Object.values(progress).reduce((a, v) => a + (v.correct  || 0), 0)
  const overallAcc    = totalAttempts ? Math.round(totalCorrect / totalAttempts * 100) : 0
  const coverage      = Math.round(practiced.length / SIGNS.length * 100)

  const handleReset = () => {
    if (!window.confirm('Reset ALL practice history? This cannot be undone.')) return
    localStorage.removeItem('sb_progress')
    localStorage.removeItem('sb_streak')
    localStorage.removeItem('sb_streak_day')
    setProgress({})
    forceUpdate(n => n + 1)
  }

  // Sort signs: practiced first (best-to-worst acc), then unpracticed
  const sortedSigns = [...practiced.sort((a, b) => {
    const pa = progress[a.id]?.bestAcc || 0
    const pb = progress[b.id]?.bestAcc || 0
    return pb - pa
  }), ...SIGNS.filter(s => !progress[s.id]?.practiced)]

  return (
    <main className="progress-page page-wrapper">
      <div className="container">
        <div className="progress-header animate-fade-in-up">
          <div>
            <h1>My Progress 📊</h1>
            <p>Your practice history is saved locally in this browser. No account needed.</p>
          </div>
          <button className="btn btn-ghost btn-sm" onClick={handleReset}>Reset History</button>
        </div>

        {/* Summary cards */}
        <div className="prog-stats stagger-children">
          {[
            { icon:'🏅', num: practiced.length,       label:'Signs Practiced',        color:'var(--color-primary)' },
            { icon:'📊', num: overallAcc + '%',        label:'Overall Accuracy',       color:'var(--color-secondary)' },
            { icon:'🔢', num: totalAttempts,           label:'Total Attempts',         color:'var(--color-warning)' },
            { icon:'🔥', num: streak,                  label:'Day Streak',             color:'var(--color-accent)' },
            { icon:'📈', num: coverage + '%',          label:`Coverage (of ${SIGNS.length} signs)`, color:'var(--color-info)' },
            { icon:'✅', num: totalCorrect,            label:'Correct Attempts',       color:'var(--color-success)' },
          ].map(s => (
            <div key={s.label} className="prog-stat-card animate-fade-in-up">
              <div className="psc-icon">{s.icon}</div>
              <div className="psc-num" style={{ color: s.color }}>{s.num}</div>
              <div className="psc-label">{s.label}</div>
            </div>
          ))}
        </div>

        {/* Overall progress bar */}
        <div className="prog-coverage-bar" style={{ marginBottom:'var(--space-10)' }}>
          <div style={{ display:'flex', justifyContent:'space-between', marginBottom:'var(--space-2)' }}>
            <span style={{ fontWeight:600 }}>Signs covered</span>
            <span style={{ color:'var(--color-primary)', fontWeight:700 }}>{practiced.length} / {SIGNS.length}</span>
          </div>
          <div className="progress-bar-container" style={{ height:12 }}>
            <div className="progress-bar-fill" style={{ width: coverage + '%' }} />
          </div>
        </div>

        {/* Per-sign table */}
        <h2 style={{ marginBottom:'var(--space-6)' }}>Sign-by-Sign Breakdown</h2>

        {practiced.length === 0 ? (
          <div className="prog-empty">
            <p>🎯</p>
            <p>No practice data yet.</p>
            <Link to="/learn" className="btn btn-primary">Start Practicing →</Link>
          </div>
        ) : (
          <div className="prog-table-wrap">
            <table className="prog-table">
              <thead>
                <tr>
                  <th>Sign</th>
                  <th>Category</th>
                  <th>Attempts</th>
                  <th>Correct</th>
                  <th>Accuracy</th>
                  <th>Best Confidence</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {sortedSigns.map(sign => {
                  const p = progress[sign.id]
                  if (!p?.practiced) {
                    return (
                      <tr key={sign.id} className="prog-row-unpracticed">
                        <td><strong>{signLabel(sign.id)}</strong></td>
                        <td><span className="text-muted">{sign.category}</span></td>
                        <td colSpan={4}><span className="text-muted">Not practiced yet</span></td>
                        <td><Link to={`/practice/${sign.id}`} className="btn btn-sm btn-primary">Practice</Link></td>
                      </tr>
                    )
                  }
                  const acc     = p.attempts ? Math.round(p.correct / p.attempts * 100) : 0
                  const bestPct = Math.round((p.bestAcc || 0) * 100)
                  return (
                    <tr key={sign.id}>
                      <td>
                        <div style={{ display:'flex', alignItems:'center', gap:'var(--space-2)' }}>
                          <span>{sign.icon}</span>
                          <strong>{signLabel(sign.id)}</strong>
                        </div>
                      </td>
                      <td><span style={{ fontSize:'var(--font-size-sm)', color: sign.color }}>{sign.category}</span></td>
                      <td>{p.attempts}</td>
                      <td>{p.correct}</td>
                      <td>
                        <div style={{ display:'flex', alignItems:'center', gap:'var(--space-2)' }}>
                          <div style={{ width:60 }}>
                            <div className="progress-bar-container" style={{ height:6 }}>
                              <div className="progress-bar-fill"
                                   style={{ width: acc+'%', background: acc >= 70 ? 'var(--color-success)' : acc >= 40 ? 'var(--color-warning)' : 'var(--color-error)' }} />
                            </div>
                          </div>
                          <span style={{ fontWeight:700, color: acc >= 70 ? 'var(--color-success)' : acc >= 40 ? 'var(--color-warning)' : 'var(--color-error)' }}>
                            {acc}%
                          </span>
                        </div>
                      </td>
                      <td><strong>{bestPct}%</strong></td>
                      <td><Link to={`/practice/${sign.id}`} className="btn btn-sm btn-outline">Practice</Link></td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}

        <div className="alert alert-info" style={{ marginTop:'var(--space-8)' }}>
          <span>💾</span>
          <div>
            <strong>Local storage only.</strong> Progress is saved in your browser (localStorage).
            It is not uploaded anywhere. Clearing browser data will erase it.
          </div>
        </div>
      </div>
    </main>
  )
}
