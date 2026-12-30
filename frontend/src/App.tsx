import { BrowserRouter, Routes, Route, Link, useLocation } from 'react-router-dom'
import { BriefForm } from './pages/BriefForm'
import { PlanView } from './pages/PlanView'
import { Dashboard } from './pages/Dashboard'
import './index.css'

function Navbar() {
  const { pathname } = useLocation()
  const isHome = pathname === '/'
  const isBrief = pathname.startsWith('/brief')

  return (
    <nav className="sticky top-0 z-40 h-14 bg-white/95 backdrop-blur-sm border-b border-[#E2E8F0]">
      <div className="max-w-7xl mx-auto h-full px-6 flex items-center justify-between gap-4">
        <div className="flex items-center gap-6">
          <Link to="/" className="flex items-center gap-2.5 group">
            <span className="h-7 w-7 rounded-lg bg-[#4F46E5] flex items-center justify-center shadow-card">
              <svg viewBox="0 0 16 16" className="w-4 h-4 text-white" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
                <path d="M3 11l3-3 2.5 2.5L13 5" />
                <path d="M10 5h3v3" />
              </svg>
            </span>
            <span className="font-display text-[17px] font-bold tracking-tight text-[#0F172A]">
              Spend It Right
            </span>
          </Link>

          <div className="hidden sm:flex items-center gap-1">
            <Link
              to="/"
              className={`px-3 py-1.5 rounded-md text-sm font-medium transition-colors ${
                isHome
                  ? 'bg-[#EEF2FF] text-[#3730A3]'
                  : 'text-[#64748B] hover:text-[#0F172A] hover:bg-[#F1F5F9]'
              }`}
            >
              Dashboard
            </Link>
            <Link
              to="/brief"
              className={`px-3 py-1.5 rounded-md text-sm font-medium transition-colors ${
                isBrief
                  ? 'bg-[#EEF2FF] text-[#3730A3]'
                  : 'text-[#64748B] hover:text-[#0F172A] hover:bg-[#F1F5F9]'
              }`}
            >
              Campaign Brief
            </Link>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <span className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#F1F5F9] border border-[#E2E8F0] text-xs font-medium text-[#475569] tabular-nums">
            <span className="h-1.5 w-1.5 rounded-full bg-[#059669]" />
            Budget cap ₹10,00,000
          </span>
          <Link to="/brief" className="btn-primary text-xs sm:text-sm py-1.5 px-3">
            New Plan
          </Link>
        </div>
      </div>
    </nav>
  )
}

function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A]">
        <Navbar />
        <main className="max-w-7xl mx-auto px-4 sm:px-6 py-8">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/brief" element={<BriefForm />} />
            <Route path="/plan/:planId" element={<PlanView />} />
          </Routes>
        </main>
        <footer className="max-w-7xl mx-auto px-4 sm:px-6 py-6 border-t border-[#E2E8F0] text-xs text-[#64748B] flex flex-wrap items-center justify-between gap-2">
          <span>Spend It Right · UDGAM &apos;27 EnCode × Live2.ai</span>
          <span>Data: YouNiverse (CC-BY-4.0) · Deterministic ML + Grounded LLM</span>
        </footer>
      </div>
    </BrowserRouter>
  )
}

export default App
