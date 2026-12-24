import { BrowserRouter, Routes, Route, Link } from 'react-router-dom'
import { BriefForm } from './pages/BriefForm'
import { PlanView } from './pages/PlanView'
import { Dashboard } from './pages/Dashboard'
import './index.css'

function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-gray-50">
        <nav className="bg-white border-b border-gray-200 px-6 py-4">
          <div className="max-w-7xl mx-auto flex items-center justify-between">
            <Link to="/" className="text-2xl font-bold text-gray-900">Spend It Right</Link>
            <div className="flex gap-4">
              <Link to="/" className="text-gray-600 hover:text-gray-900">Dashboard</Link>
              <Link to="/brief" className="text-gray-600 hover:text-gray-900">New Plan</Link>
            </div>
          </div>
        </nav>
        <main className="max-w-7xl mx-auto px-4 py-8">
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