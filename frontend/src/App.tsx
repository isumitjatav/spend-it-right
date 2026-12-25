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
    <nav className="sticky top-0 z-40 bg-[#0a0a0c]/75 backdrop-blur-xl border-b border-white/10">
      <div className="max-w-7xl mx-auto px-6 py-3.5 flex items-center justify-between">
        <Link to="/" className="flex items-center gap-2.5 group">
          <span className="h-2.5 w-2.5 rounded-full bg-[#00d9ff] shadow-[0_0_12px_rgba(0,217,255,0.9)] group-hover:bg-emerald-400 transition-colors" />
          <span className="text-xl font-bold tracking-tight text-zinc-100">
            Spend It Right
          </span>
        </Link>
        <div className="flex items-center gap-2">
          <Link
            to="/"
            className={`px-3.5 py-1.5 rounded-lg text-sm font-medium transition-all duration-200 border ${
              isHome
                ? 'bg-[#00d9ff]/10 text-[#00d9ff] border-[#00d9ff]/30 shadow-[0_0_16px_-6px_rgba(0,217,255,0.5)]'
                : 'text-zinc-400 border-transparent hover:text-zinc-100 hover:bg-white/[0.05]'
            }`}
          >
            Dashboard
          </Link>
          <Link
            to="/brief"
            className={`px-3.5 py-1.5 rounded-lg text-sm font-medium transition-all duration-200 border ${
              isBrief
                ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35 shadow-[0_0_16px_-6px_rgba(16,185,129,0.5)]'
                : 'text-zinc-400 border-transparent hover:text-zinc-100 hover:bg-white/[0.05]'
            }`}
          >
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
      <div className="min-h-screen bg-[#050505] text-zinc-100">
        <Navbar />
        <main className="max-w-7xl mx-auto px-4 sm:px-6 py-8">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/brief" element={<BriefForm />} />
            <Route path="/plan/:planId" element={<PlanView />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  )
}

export default App
