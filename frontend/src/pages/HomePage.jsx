// HomePage.jsx – Landing page (English, no login)
import React from 'react'
import { Link } from 'react-router-dom'
import { DEFAULT_BACKEND } from '../lib/signs25.js'
import { useSignCatalog } from '../lib/signbridgeApi.js'
import './HomePage.css'

const FEATURES = [
  {
    icon: '📸',
    title: 'Sign-to-Text Recognition',
    desc: 'Sign in front of your laptop camera. The AI recognizes your sign in real time and shows you the predicted word, confidence score, and feedback.',
    color: '#6C63FF',
    bg: '#ede9ff',
    link: '/practice',
    cta: 'Start Practicing',
    points: ['MediaPipe hand & body tracking', 'GRU deep learning model', 'Real confidence score (not fake)', 'Instant feedback on every attempt'],
  },
  {
    icon: '🤖',
    title: 'Text-to-Sign Avatar',
    desc: 'Type an English word or phrase and watch a 3D avatar perform the matching sign sequence – with play, pause, replay and speed controls.',
    color: '#009688',
    bg: '#e0faf7',
    link: '/translate',
    cta: 'Try the Translator',
    points: ['{N} ASL signs supported', 'Smooth 3D avatar animation', 'Phrase playback in order', 'Clear "not supported" message'],
  },
]


export default function HomePage() {
  // Counts and the sign list come from the model the backend has loaded (25 or 100 signs)
  const { catalog, offline } = useSignCatalog(DEFAULT_BACKEND)
  const N = catalog.length
  const SIGNS = catalog.map(s => s.id)
  const trainingVideos = N >= 100 ? '3,113' : '782'
  return (
    <main className="home-page">
      {/* Hero */}
      <section className="home-hero">
        <div className="hero-blob hero-blob-1" aria-hidden="true" />
        <div className="hero-blob hero-blob-2" aria-hidden="true" />
        <div className="container hero-grid">
          <div className="hero-left animate-fade-in-up">
            <div className="hero-badge">🇺🇸 American Sign Language · {N} Signs</div>
            <h1 className="hero-title">
              Learn ASL with<br />
              <span className="gradient-text">Real AI Feedback</span>
            </h1>
            <p className="hero-sub">
              SignBridge AI uses your webcam and a GRU deep-learning model to recognize
              your signs, score your performance, and animate a 3D avatar — all on your laptop.
            </p>
            <div className="hero-btns">
              <Link to="/practice" className="btn btn-primary btn-lg">🎯 Start Practicing</Link>
              <Link to="/translate" className="btn btn-outline btn-lg">🤖 Text → Sign</Link>
            </div>
            <div className="hero-stats">
              <div className="hstat"><span className="hstat-n">{N}</span><span className="hstat-l">ASL Signs</span></div>
              <div className="hstat"><span className="hstat-n">{trainingVideos}</span><span className="hstat-l">Training Videos</span></div>
              <div className="hstat"><span className="hstat-n">AI</span><span className="hstat-l">GRU Model</span></div>
            </div>
          </div>
          <div className="hero-right animate-float" aria-hidden="true">
            <div className="hero-card">
              <div className="hero-card-sign">🤟</div>
              <div className="hero-card-label">AI is watching…</div>
              <div className="hero-card-result">
                <div className="hcr-row"><span>Predicted:</span><strong>HELLO</strong></div>
                <div className="hcr-row"><span>Confidence:</span><strong className="text-success">91%</strong></div>
                <div className="hcr-row"><span>Result:</span><strong className="text-success">✓ Correct</strong></div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Features */}
      <section className="home-features">
        <div className="container">
          <div className="section-title">
            <h2>Two AI-Powered Features</h2>
            <p>Both features share the same {N}-sign ASL dictionary built from the ASL Citizen dataset.</p>
          </div>
          <div className="feat-grid stagger-children">
            {FEATURES.map(f => (
              <div key={f.title} className="feat-card animate-fade-in-up">
                <div className="feat-icon-wrap" style={{ background: f.bg }}>
                  <span className="feat-icon">{f.icon}</span>
                </div>
                <h3 className="feat-title">{f.title}</h3>
                <p className="feat-desc">{f.desc}</p>
                <ul className="feat-points">
                  {f.points.map(p => p.replace('{N}', N)).map(p => (
                    <li key={p}>
                      <span className="feat-dot" style={{ background: f.color }} />
                      {p}
                    </li>
                  ))}
                </ul>
                <Link to={f.link} className="btn btn-sm feat-btn" style={{ background: f.color, color: '#fff' }}>
                  {f.cta} →
                </Link>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Signs */}
      <section className="home-signs">
        <div className="container">
          <div className="section-title">
            <h2>Supported Signs</h2>
            <p>{N} isolated ASL signs from the ASL Citizen dataset (Desai et al., 2023)</p>
            {offline && (
              <p className="catalog-offline-note" role="status" style={{ marginInline: 'auto' }}>
                The AI service isn't running, so only the original 25 signs are listed.
              </p>
            )}
          </div>
          <div className="signs-cloud">
            {SIGNS.map(s => (
              <Link key={s} to={`/practice/${encodeURIComponent(s)}`} className="sign-pill">{s}</Link>
            ))}
          </div>
        </div>
      </section>

      {/* CTA */}
      <section className="home-cta">
        <div className="container">
          <div className="cta-box">
            <h2>Ready to start?</h2>
            <p>No account needed — just open the camera and begin.</p>
            <div style={{ display:'flex', gap:'1rem', justifyContent:'center', flexWrap:'wrap' }}>
              <Link to="/practice" className="btn btn-primary btn-lg">Start Practicing 🎯</Link>
              <Link to="/learn"    className="btn btn-outline btn-lg">View All Lessons</Link>
            </div>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer className="home-footer">
        <div className="container">
          <p>
            🤟 <strong>SignBridge AI</strong> · AI Engineering Graduation Project ·
            Data: ASL Citizen (Desai et al., 2023, arXiv:2304.05934) ·
            Built with React + FastAPI + PyTorch
          </p>
        </div>
      </footer>
    </main>
  )
}
