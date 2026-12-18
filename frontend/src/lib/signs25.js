// signs25.js - the original 25 signs with their hand-written categories, icons and short
// descriptions. Used as the fallback list when the backend is unreachable, and to enrich
// the backend catalog for these 25 signs. (Moved here from LearnPage.jsx unchanged.)
export const SIGNS = [
  // Greetings & Politeness
  { id: 'HELLO',    category: 'Greetings',       color: '#6C63FF', icon: '👋', desc: 'Wave hand near temple' },
  { id: 'THANK YOU',category: 'Greetings',       color: '#6C63FF', icon: '🙏', desc: 'Flat hand from chin outward' },
  { id: 'PLEASE',   category: 'Greetings',       color: '#6C63FF', icon: '😊', desc: 'Rub chest in a circle' },
  { id: 'SORRY',    category: 'Greetings',       color: '#6C63FF', icon: '💙', desc: 'Fist rubbed on chest' },
  // Yes/No & Basic Responses
  { id: 'YES',      category: 'Basic Responses', color: '#00BFA6', icon: '✅', desc: 'Fist nods like a head' },
  { id: 'NO',       category: 'Basic Responses', color: '#00BFA6', icon: '❌', desc: 'Two fingers tap thumb' },
  { id: 'HELP',     category: 'Basic Responses', color: '#00BFA6', icon: '🆘', desc: 'Fist on open palm, lift up' },
  // Question Words
  { id: 'WHAT',     category: 'Questions',       color: '#F59E0B', icon: '❓', desc: 'Fingers wiggle side to side' },
  { id: 'WHERE',    category: 'Questions',       color: '#F59E0B', icon: '📍', desc: 'Index finger waves side to side' },
  { id: 'WHO',      category: 'Questions',       color: '#F59E0B', icon: '👤', desc: 'L-shape near chin, circular' },
  { id: 'WHY',      category: 'Questions',       color: '#F59E0B', icon: '🤔', desc: 'Middle finger from forehead' },
  { id: 'HOW',      category: 'Questions',       color: '#F59E0B', icon: '💭', desc: 'Bent hands roll forward' },
  // Needs & Feelings
  { id: 'WANT',     category: 'Needs',           color: '#EF4444', icon: '🤲', desc: 'Clawed hands pull toward body' },
  { id: 'NEED',     category: 'Needs',           color: '#EF4444', icon: '📌', desc: 'Index finger bends downward' },
  { id: 'LIKE',     category: 'Needs',           color: '#EF4444', icon: '👍', desc: 'Middle finger and thumb from chest' },
  // Actions
  { id: 'EAT',      category: 'Actions',         color: '#10B981', icon: '🍽️', desc: 'Fingers meet thumb to mouth' },
  { id: 'DRINK',    category: 'Actions',         color: '#10B981', icon: '🥤', desc: 'C-hand to mouth, tip back' },
  { id: 'WATER',    category: 'Actions',         color: '#10B981', icon: '💧', desc: 'W-hand taps chin twice' },
  { id: 'GO',       category: 'Actions',         color: '#10B981', icon: '🚀', desc: 'Both index fingers arc forward' },
  { id: 'FINISH',   category: 'Actions',         color: '#10B981', icon: '🏁', desc: 'Open hands flip outward' },
  // People & Places
  { id: 'MOTHER',   category: 'People & Places', color: '#8B5CF6', icon: '👩', desc: 'Thumb taps chin' },
  { id: 'FAMILY',   category: 'People & Places', color: '#8B5CF6', icon: '👨‍👩‍👧', desc: 'F-hands circle outward' },
  { id: 'DOCTOR',   category: 'People & Places', color: '#8B5CF6', icon: '👨‍⚕️', desc: 'D/M hand touches inner wrist' },
  { id: 'SCHOOL',   category: 'People & Places', color: '#8B5CF6', icon: '🏫', desc: 'Clap flat hands twice' },
  { id: 'WORK',     category: 'People & Places', color: '#8B5CF6', icon: '💼', desc: 'Fists tap together twice' },
]

// Colour for groups that only exist in the 100-sign catalog
export const CATEGORY_COLORS = {
  'Greetings': '#6C63FF', 'Basic Responses': '#00BFA6', 'Questions': '#F59E0B', 'Needs': '#EF4444',
  'Actions': '#10B981', 'People & Places': '#8B5CF6', 'People': '#8B5CF6', 'Feelings': '#EF4444',
  'Time': '#3B82F6', 'Places & Things': '#8B5CF6', 'Other': '#64748B',
}

export const DEFAULT_BACKEND = 'http://localhost:8001'

// In ASL one sign can stand for several English words. The model keeps a short id
// (used in URLs and lookups); these are the names shown on screen.
export const SIGN_LABELS = {
  'ME': 'I / ME',
  'DO': 'DO / DOES',
  'HE': 'HE / SHE / IT',
  'HIS': 'HIS / HER / ITS',
  'THEY': 'THEY / THEM',
}
export const signLabel = (id) => (id && SIGN_LABELS[id]) || id
