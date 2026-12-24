import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { BarChart2, Users, DollarSign, TrendingUp, AlertCircle } from 'lucide-react'
import axios from 'axios'

interface StatCard {
  title: string
  value: string
  icon: React.ReactNode
  color: string
}

interface Brief {
  id: number
  name: string
  brand: string
  goal: string
  budget: number
  created_at: string
}

interface Plan {
  id: number
  brief_id: number
  plan_date: string
  total_budget: number
  allocated_budget: number
  status: string
  created_at: string
}

export function Dashboard() {
  const [stats, setStats] = useState<Record<string, any>>({})
  const [briefs, setBriefs] = useState<Brief[]>([])
  const [plans, setPlans] = useState<Plan[]>([])
  const [evalRes, setEvalRes] = useState<any>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetchData()
  }, [])

  const fetchData = async () => {
    try {
      const [statsRes, briefsRes, plansRes] = await Promise.all([
        axios.get('/api/stats'),
        axios.get('/api/briefs'),
        axios.get('/api/plans'),
      ])
      setStats(statsRes.data)
      setBriefs(briefsRes.data)
      setPlans(plansRes.data)
      try {
        const ev = await axios.get('/api/evaluation')
        setEvalRes(ev.data)
      } catch {
        setEvalRes(null)
      }
    } catch (error) {
      console.error('Failed to fetch dashboard data:', error)
    } finally {
      setLoading(false)
    }
  }

  const statCards: StatCard[] = [
    { title: 'Creators in Database', value: stats.creators?.toLocaleString() || '0', icon: <Users className="w-6 h-6" />, color: 'text-blue-600' },
    { title: 'Total Posts', value: stats.posts?.toLocaleString() || '0', icon: <BarChart2 className="w-6 h-6" />, color: 'text-green-600' },
    { title: 'Tracked Topics', value: stats.topics?.toLocaleString() || '0', icon: <TrendingUp className="w-6 h-6" />, color: 'text-purple-600' },
    { title: 'Budget per Plan', value: '₹10,00,000', icon: <DollarSign className="w-6 h-6" />, color: 'text-orange-600' },
  ]

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="animate-spin rounded-full h-12 w-12 border-4 border-blue-600 border-t-transparent"></div>
      </div>
    )
  }

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-3xl font-bold text-gray-900">Dashboard</h2>
        <p className="text-gray-600 mt-1">Multi-agent creator budget allocation system</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        {statCards.map((card, i) => (
          <div key={i} className="card">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-gray-500">{card.title}</p>
                <p className="text-3xl font-bold text-gray-900 mt-1">{card.value}</p>
              </div>
              <div className={`p-3 rounded-xl bg-opacity-10 ${card.color.replace('text-', 'bg-')}`}>
                {card.icon}
              </div>
            </div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-lg font-semibold text-gray-900">Campaign Briefs</h3>
            <Link to="/brief" className="btn-primary text-sm">Create Brief</Link>
          </div>
          {briefs.length === 0 ? (
            <p className="text-gray-500 text-center py-8">No briefs created yet. Create your first campaign brief.</p>
          ) : (
            <div className="space-y-3 max-h-64 overflow-y-auto">
              {briefs.slice(0, 5).map((brief) => (
                <Link key={brief.id} to={`/brief?brief_id=${brief.id}`} className="block p-4 hover:bg-gray-50 rounded-lg border border-gray-100 transition-colors">
                  <div className="flex items-center justify-between">
                    <div>
                      <p className="font-medium text-gray-900">{brief.name}</p>
                      <p className="text-sm text-gray-500">{brief.brand} • {brief.goal}</p>
                    </div>
                    <div className="text-right">
                      <p className="font-semibold text-gray-900">₹{brief.budget.toLocaleString()}</p>
                      <p className="text-xs text-gray-400">{new Date(brief.created_at).toLocaleDateString()}</p>
                    </div>
                  </div>
                </Link>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Recent Spending Plans</h3>
          {plans.length === 0 ? (
            <p className="text-gray-500 text-center py-8">No plans generated yet. Create a brief and generate a plan.</p>
          ) : (
            <div className="space-y-3">
              {plans.slice(0, 5).map((plan) => (
                <Link key={plan.id} to={`/plan/${plan.id}`} className="block p-4 hover:bg-gray-50 rounded-lg border border-gray-100 transition-colors">
                  <div className="flex items-center justify-between">
                    <div>
                      <p className="font-medium text-gray-900">Plan #{plan.id}</p>
                      <p className="text-sm text-gray-500">Brief #{plan.brief_id} • {plan.status}</p>
                    </div>
                    <div className="text-right">
                      <p className="font-semibold text-gray-900">₹{plan.allocated_budget?.toLocaleString() || '0'} / ₹{plan.total_budget?.toLocaleString() || '0'}</p>
                      <p className="text-xs text-gray-400">{new Date(plan.created_at).toLocaleDateString()}</p>
                    </div>
                  </div>
                </Link>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold text-gray-900 mb-4">How It Works</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="text-center p-4">
            <div className="w-16 h-16 mx-auto mb-4 bg-blue-100 rounded-full flex items-center justify-center">
              <TrendingUp className="w-8 h-8 text-blue-600" />
            </div>
            <h4 className="font-medium text-gray-900 mb-2">Trend Scout</h4>
            <p className="text-sm text-gray-600">Forecasts topic growth over 4 weeks using Prophet time-series models</p>
          </div>
          <div className="text-center p-4">
            <div className="w-16 h-16 mx-auto mb-4 bg-green-100 rounded-full flex items-center justify-center">
              <BarChart2 className="w-8 h-8 text-green-600" />
            </div>
            <h4 className="font-medium text-gray-900 mb-2">Influencer Intel</h4>
            <p className="text-sm text-gray-600">Predicts creator post performance with 80% confidence intervals (LightGBM)</p>
          </div>
          <div className="text-center p-4">
            <div className="w-16 h-16 mx-auto mb-4 bg-red-100 rounded-full flex items-center justify-center">
              <AlertCircle className="w-8 h-8 text-red-600" />
            </div>
            <h4 className="font-medium text-gray-900 mb-2">Campaign Auditor</h4>
            <p className="text-sm text-gray-600">Detects anomalous behavior: spikes, gaps, and topic swaps</p>
          </div>
        </div>
      </div>

      {evalRes && (
        <div className="card">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Appendix Evaluation Snapshot (YouNiverse)</h3>
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4 text-sm">
            <div className="p-3 bg-gray-50 rounded-lg">
              <p className="text-gray-500">Intel 80% Coverage</p>
              <p className="text-xl font-bold text-gray-900">{(evalRes.influencer_intel.combined_test_coverage_80 * 100).toFixed(1)}%</p>
              <p className="text-xs text-gray-500">Width {evalRes.influencer_intel.combined_test_width.toFixed(2)} vs {evalRes.influencer_intel.baseline_interval_width.toFixed(2)}</p>
            </div>
            <div className="p-3 bg-gray-50 rounded-lg">
              <p className="text-gray-500">Trend Scout (Top-10)</p>
              <p className="text-xl font-bold text-gray-900">{evalRes.trend_scout.avg_model_hits.toFixed(2)} / 10</p>
              <p className="text-xs text-gray-500">Last mo: {evalRes.trend_scout.avg_last_month_hits.toFixed(2)} · Rand: 2.00</p>
            </div>
            <div className="p-3 bg-gray-50 rounded-lg">
              <p className="text-gray-500">Campaign Auditor</p>
              <p className="text-xl font-bold text-gray-900">{evalRes.campaign_auditor.avg_caught_total.toFixed(2)} / 10</p>
              <p className="text-xs text-gray-500">Jump base: {evalRes.campaign_auditor.baseline_avg_caught_total.toFixed(2)} / 10</p>
            </div>
            <div className="p-3 bg-gray-50 rounded-lg">
              <p className="text-gray-500">Spending Plan (5 Dates)</p>
              <p className="text-xl font-bold text-gray-900">{(evalRes.spending_plan.totals.full_agents / 1e6).toFixed(2)}M</p>
              <p className="text-xs text-gray-500">Followers: {(evalRes.spending_plan.totals.most_followed_baseline / 1e6).toFixed(2)}M</p>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}