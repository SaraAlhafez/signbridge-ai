// App.jsx – Root component
// No login/auth. All routes are public (university requirement).
// All text is English.

import React from 'react'
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'

import Navbar        from './components/Navbar.jsx'
import HomePage      from './pages/HomePage.jsx'
import LearnPage     from './pages/LearnPage.jsx'
import PracticePage  from './pages/PracticePage.jsx'
import TranslatePage from './pages/TranslatePage.jsx'
import ProgressPage  from './pages/ProgressPage.jsx'
import DictionaryPage from './pages/DictionaryPage.jsx'
import TeachPage     from './pages/TeachPage.jsx'

export default function App() {
  return (
    <BrowserRouter>
      <Navbar />
      <Routes>
        <Route path="/"            element={<HomePage />} />
        <Route path="/learn"       element={<LearnPage />} />
        <Route path="/teacher"     element={<PracticePage />} />
        <Route path="/practice"    element={<PracticePage />} />
        <Route path="/practice/:signId" element={<PracticePage />} />
        <Route path="/translator"  element={<TranslatePage />} />
        <Route path="/translate"   element={<TranslatePage />} />
        <Route path="/progress"    element={<ProgressPage />} />
        <Route path="/dictionary"  element={<DictionaryPage />} />
        <Route path="/teach"       element={<TeachPage />} />
        <Route path="*"            element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  )
}
