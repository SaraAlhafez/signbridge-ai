// DictionaryPage.jsx – Browse every ASL sign the loaded model supports (25 or 100)
import React, { useState } from 'react'
import { Link } from 'react-router-dom'
import { DEFAULT_BACKEND, signLabel } from '../lib/signs25.js'
import { useSignCatalog } from '../lib/signbridgeApi.js'
import './DictionaryPage.css'

export default function DictionaryPage() {
  const [search, setSearch] = useState('')
  const { catalog: SIGNS, offline } = useSignCatalog(DEFAULT_BACKEND)

  const filtered = SIGNS.filter(s =>
    s.id.toLowerCase().includes(search.toLowerCase()) ||
    s.category.toLowerCase().includes(search.toLowerCase())
  )

  return (
    <main className="dict-page page-wrapper">
      <div className="container">
        <div className="dict-header animate-fade-in-up">
          <div>
            <h1>ASL Dictionary 📖</h1>
            <p>All {SIGNS.length} signs supported by SignBridge AI, from the ASL Citizen dataset.</p>
            {offline && (
              <p className="catalog-offline-note" role="status">
                The AI service isn't running, so only the original 25 signs are listed. The full list appears as soon as it starts.
              </p>
            )}
          </div>
        </div>

        {/* Search */}
        <div className="dict-search">
          <input
            id="dict-search-input"
            type="text"
            className="form-input dict-search-input"
            placeholder="Search signs or categories…"
            value={search}
            onChange={e => setSearch(e.target.value)}
          />
          <span className="dict-count">{filtered.length} of {SIGNS.length} signs</span>
        </div>

        {/* Grid */}
        <div className="dict-grid stagger-children">
          {filtered.map(sign => (
            <div key={sign.id} className="dict-card animate-fade-in-up">
              <div className="dict-card-icon" style={{ background: sign.color + '18' }}>
                <span>{sign.icon || sign.id.charAt(0)}</span>
              </div>
              <div className="dict-card-body">
                <h3 className="dict-sign-name">{signLabel(sign.id)}</h3>
                <span className="badge badge-primary dict-cat-badge" style={{ background: sign.color + '15', color: sign.color }}>
                  {sign.category}
                </span>
                <p className="dict-sign-desc">{sign.desc || 'Example clips from real signers in Teacher Mode.'}</p>
              </div>
              <Link
                to={`/practice/${encodeURIComponent(sign.id)}`}
                className="btn btn-sm dict-practice-btn"
                style={{ background: sign.color, color: '#fff' }}
              >
                Practice →
              </Link>
            </div>
          ))}
        </div>

        {filtered.length === 0 && (
          <div style={{ textAlign:'center', padding:'var(--space-16)', color:'var(--color-text-muted)' }}>
            <p style={{ fontSize:'2rem' }}>🔍</p>
            <p>No signs matched "<strong>{search}</strong>"</p>
          </div>
        )}

        <div className="dict-note">
          <div className="alert alert-info">
            <span>📚</span>
            <div>
              <strong>Citation:</strong> Desai, A., et al. "ASL Citizen: A Community-Sourced Dataset for Advancing
              Isolated Sign Language Recognition." 2023. arXiv:2304.05934.
              Used under the Microsoft Research License for non-commercial academic research only.
            </div>
          </div>
        </div>
      </div>
    </main>
  )
}
