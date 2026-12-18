// Navbar.jsx – Top navigation bar (English, no login)
import React, { useState } from 'react'
import { NavLink, Link } from 'react-router-dom'
import './Navbar.css'

export default function Navbar() {
  const [open, setOpen] = useState(false)

  const links = [
    { to: '/learn',       label: '📚 Learn' },
    { to: '/practice',    label: '🎓 AI Teacher' },
    { to: '/translate',   label: '🗣️ Sign Translator' },
    { to: '/teach',       label: '🧠 Teach the AI' },
    { to: '/dictionary',  label: '📖 Dictionary' },
    { to: '/progress',    label: '📊 Progress' },
  ]

  return (
    <nav className="navbar" aria-label="Main navigation">
      <div className="navbar-inner">
        {/* Logo */}
        <Link to="/" className="navbar-logo" onClick={() => setOpen(false)}>
          <span className="navbar-logo-icon" aria-hidden="true">🤟</span>
          <span>Sign<span className="accent">Bridge</span> AI</span>
        </Link>

        {/* Desktop links */}
        <div className="navbar-links">
          {links.map(l => (
            <NavLink
              key={l.to}
              to={l.to}
              className={({ isActive }) => 'nav-link' + (isActive ? ' active' : '')}
            >
              {l.label}
            </NavLink>
          ))}
        </div>

        {/* Mobile toggle */}
        <button
          className="navbar-toggle"
          onClick={() => setOpen(o => !o)}
          aria-label="Toggle menu"
          aria-expanded={open}
        >
          {open ? '✕' : '☰'}
        </button>
      </div>

      {/* Mobile menu */}
      {open && (
        <div className="navbar-mobile">
          {links.map(l => (
            <NavLink
              key={l.to}
              to={l.to}
              className={({ isActive }) => 'mob-link' + (isActive ? ' active' : '')}
              onClick={() => setOpen(false)}
            >
              {l.label}
            </NavLink>
          ))}
        </div>
      )}
    </nav>
  )
}
