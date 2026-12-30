import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { BarChart2, Users, DollarSign, TrendingUp, AlertCircle } from 'lucide-react'
import axios from 'axios'

interface StatCard {
  title: string
  value: string
  icon: React.ReactNode
  accent: string
  iconWrap: string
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

function DashboardSkeleton() {
  return (
    <div className="space-y-8" aria-label="Loading dashboard">
      <div className="space-y-2.5">
        <div className="skeleton h-8 w-44" />
        <div className="skeleton h-4 w-72" />
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="card space-y-4">
            <div className="flex items-center justify-between">
              <div className="space-y-2.5 flex-1">
                <div className="skeleton h-3.5 w-28" />
                <div className="skeleton h-8 w-24" />
              </div>
              <div className="skeleton h-12 w-12 rounded-xl" />
            </div>
          </div>
        ))}
      </div>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {[0, 1].map((i) => (
          <div key={i} className="card space-y-3">
            <div className="skeleton h-5 w-40 mb-2" />
            <div className="skeleton h-16 w-full" />
            <div className="skeleton h-16 w-full" />
            <div className="skeleton h-16 w-full" />
          </div>
        ))}
      </div>
    </div>
  )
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
    {
      title: 'Creators in Database',
      value: stats.creators?.toLocaleString() || '0',
      icon: <Users className="w-6 h-6" />,
      accent: 'text-[#00d9ff]',
      iconWrap: 'bg-[#00d9ff]/10 border-[#00d9ff]/25 text-[#00d9ff]',
    },
    {
      title: 'Total Posts',
      value: stats.posts?.toLocaleString() || '0',
      icon: <BarChart2 className="w-6 h-6" />,
      accent: 'text-emerald-400',
      iconWrap: 'bg-emerald-500/10 border-emerald-500/25 text-emerald-400',
    },
    {
      title: 'Tracked Topics',
      value: stats.topics?.toLocaleString() || '0',
      icon: <TrendingUp className="w-6 h-6" />,
      accent: 'text-[#00d9ff]',
      iconWrap: 'bg-[#00d9ff]/10 border-[#00d9ff]/25 text-[#00d9ff]',
    },
    {
      title: 'Budget per Plan',
      value: '₹10,00,000',
      icon: <DollarSign className="w-6 h-6" />,
      accent: 'text-emerald-400',
      iconWrap: 'bg-emerald-500/10 border-emerald-500/25 text-emerald-400',
    },
  ]

  if (loading) {
    return <DashboardSkeleton />
  }

  return (
    <div className="space-y-8">
      <div className="animate-fade-up">
        <h2 className="text-3xl font-bold tracking-tight text-zinc-100">Dashboard</h2>
        <p className="text-zinc-400 mt-1">Multi-agent creator budget allocation system</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        {statCards.map((card, i) => (
          <div
            key={i}
            className="card glass-hover animate-fade-up"
            style={{ animationDelay: `${i * 75}ms` }}
          >
            <div className="flex items-center justify-between gap-3">
              <div>
                <p className="text-xs font-medium uppercase tracking-wider text-zinc-400">
                  {card.title}
                </p>
                <p className={`text-3xl font-bold mt-2 tabular-nums text-zinc-50`}>
                  {card.value}
                </p>
              </div>
              <div className={`p-3 rounded-xl border ${card.iconWrap}`}>
                {card.icon}
              </div>
            </div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card animate-fade-up" style={{ animationDelay: '220ms' }}>
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-lg font-semibold text-zinc-100">Campaign Briefs</h3>
            <Link to="/brief" className="btn-primary text-sm">Create Brief</Link>
          </div>
          {briefs.length === 0 ? (
            <p className="text-zinc-500 text-center py-8">No briefs created yet. Create your first campaign brief.</p>
          ) : (
            <div className="space-y-3 max-h-72 overflow-y-auto pr-1">
              {briefs.slice(0, 5).map((brief) => (
                <Link
                  key={brief.id}
                  to={`/brief?brief_id=${brief.id}`}
                  className="block p-4 rounded-xl glass-hover"
                >
                  <div className="flex items-center justify-between gap-3">
                    <div>
                      <p className="font-medium text-zinc-100">{brief.name}</p>
                      <p className="text-sm text-zinc-400 mt-0.5">{brief.brand} • {brief.goal}</p>
                    </div>
                    <div className="text-right shrink-0">
                      <p className="font-semibold text-[#00d9ff] tabular-nums">
                        ₹{brief.budget.toLocaleString()}
                      </p>
                      <p className="text-xs text-zinc-500 mt-0.5">
                        {new Date(brief.created_at).toLocaleDateString()}
                      </p>
                    </div>
                  </div>
                </Link>
              ))}
            </div>
          )}
        </div>

        <div className="card animate-fade-up" style={{ animationDelay: '280ms' }}>
          <h3 className="text-lg font-semibold text-zinc-100 mb-4">Recent Spending Plans</h3>
          {plans.length === 0 ? (
            <p className="text-zinc-500 text-center py-8">No plans generated yet. Create a brief and generate a plan.</p>
          ) : (
            <div className="space-y-3">
              {plans.slice(0, 5).map((plan) => {
                const allocated = plan.allocated_budget || 0
                const total = plan.total_budget || 0
                const pct = total > 0 ? Math.min(100, Math.round((allocated / total) * 100)) : 0
                const isApproved = plan.status === 'approved'
                return (
                  <Link
                    key={plan.id}
                    to={`/plan/${plan.id}`}
                    className={`block p-4 rounded-xl ${isApproved ? 'glass-hover-emerald' : 'glass-hover'}`}
                  >
                    <div className="flex items-center justify-between gap-3">
                      <div className="flex items-center gap-2.5">
                        <p className="font-medium text-zinc-100">Plan #{plan.id}</p>
                        <span className={isApproved ? 'badge-green' : 'badge-gray'}>
                          {plan.status}
                        </span>
                      </div>
                      <div className="text-right shrink-0">
                        <p className="font-semibold text-zinc-100 tabular-nums text-sm">
                          ₹{allocated.toLocaleString()} <span className="text-zinc-500 font-normal">/ ₹{total.toLocaleString()}</span>
                        </p>
                      </div>
                    </div>
                    <div className="mt-2.5 flex items-center gap-3">
                      <div className="budget-bar-track h-1.5 flex-1 rounded-full">
                        <div
                          className="budget-bar-fill h-full rounded-full animate-bar-grow"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                      <span className="text-xs font-medium text-zinc-400 tabular-nums w-9 text-right">
                        {pct}%
                      </span>
                    </div>
                    <div className="flex items-center justify-between mt-1.5 text-xs text-zinc-500">
                      <span>Brief #{plan.brief_id}</span>
                      <span>{new Date(plan.created_at).toLocaleDateString()}</span>
                    </div>
                  </Link>
                )
              })}
            </div>
          )}
        </div>
      </div>

      <div className="card animate-fade-up" style={{ animationDelay: '340ms' }}>
        <h3 className="text-lg font-semibold text-zinc-100 mb-5">How It Works</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="text-center p-5 rounded-xl bg-white/[0.02] border border-white/10">
            <div className="w-14 h-14 mx-auto mb-4 bg-[#00d9ff]/10 border border-[#00d9ff]/25 rounded-2xl flex items-center justify-center">
              <TrendingUp className="w-7 h-7 text-[#00d9ff]" />
            </div>
            <h4 className="font-semibold text-zinc-100 mb-1.5">Trend Scout</h4>
            <p className="text-sm text-zinc-400">Supervised HGBR + Ridge forecaster predicting 4-week growth on a frozen pre-test topic pool</p>
          </div>
          <div className="text-center p-5 rounded-xl bg-white/[0.02] border border-white/10">
            <div className="w-14 h-14 mx-auto mb-4 bg-emerald-500/10 border border-emerald-500/25 rounded-2xl flex items-center justify-center">
              <BarChart2 className="w-7 h-7 text-emerald-400" />
            </div>
            <h4 className="font-semibold text-zinc-100 mb-1.5">Influencer Intel</h4>
            <p className="text-sm text-zinc-400">Leak-free HGBR + Huber ensemble (66 features) with Split-CQR calibrated 80% intervals</p>
          </div>
          <div className="text-center p-5 rounded-xl bg-white/[0.02] border border-white/10">
            <div className="w-14 h-14 mx-auto mb-4 bg-rose-500/10 border border-rose-500/25 rounded-2xl flex items-center justify-center">
              <AlertCircle className="w-7 h-7 text-rose-400" />
            </div>
            <h4 className="font-semibold text-zinc-100 mb-1.5">Campaign Auditor</h4>
            <p className="text-sm text-zinc-400">Boxcar LLR spike pulses, p90/p95 cadence gaps &amp; TF-IDF cosine topic-swap detection</p>
          </div>
        </div>
      </div>

      {evalRes && (
        <div className="card animate-fade-up" style={{ animationDelay: '400ms' }}>
          <h3 className="text-lg font-semibold text-zinc-100 mb-4">Appendix Evaluation Snapshot (YouNiverse)</h3>
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4 text-sm">
            <div className="p-4 rounded-xl bg-white/[0.025] border border-white/10">
              <p className="text-zinc-400 text-xs uppercase tracking-wider">Intel 80% Coverage</p>
              <p className="text-2xl font-bold text-[#00d9ff] mt-1 tabular-nums">
                {(evalRes.influencer_intel.combined_test_coverage_80 * 100).toFixed(1)}%
              </p>
              <p className="text-xs text-zinc-500 mt-1 tabular-nums">
                Width {evalRes.influencer_intel.combined_test_width.toFixed(2)} vs {evalRes.influencer_intel.baseline_interval_width.toFixed(2)}
              </p>
            </div>
            <div className="p-4 rounded-xl bg-white/[0.025] border border-white/10">
              <p className="text-zinc-400 text-xs uppercase tracking-wider">Trend Scout (Top-10)</p>
              <p className="text-2xl font-bold text-zinc-100 mt-1 tabular-nums">
                {evalRes.trend_scout.avg_model_hits.toFixed(2)} / 10
              </p>
              <p className="text-xs text-zinc-500 mt-1 tabular-nums">
                Last mo: {evalRes.trend_scout.avg_last_month_hits.toFixed(2)} · Rand: 2.00
              </p>
            </div>
            <div className="p-4 rounded-xl bg-white/[0.025] border border-white/10">
              <p className="text-zinc-400 text-xs uppercase tracking-wider">Campaign Auditor</p>
              <p className="text-2xl font-bold text-emerald-400 mt-1 tabular-nums">
                {evalRes.campaign_auditor.avg_caught_total.toFixed(2)} / 10
              </p>
              <p className="text-xs text-zinc-500 mt-1 tabular-nums">
                Jump base: {evalRes.campaign_auditor.baseline_avg_caught_total.toFixed(2)} / 10
              </p>
            </div>
            <div className="p-4 rounded-xl bg-white/[0.025] border border-white/10">
              <p className="text-zinc-400 text-xs uppercase tracking-wider">Spending Plan (5 Dates)</p>
              <p className="text-2xl font-bold text-emerald-400 mt-1 tabular-nums">
                {(evalRes.spending_plan.totals.full_agents / 1e6).toFixed(2)}M
              </p>
              <p className="text-xs text-zinc-500 mt-1 tabular-nums">
                Followers: {(evalRes.spending_plan.totals.most_followed_baseline / 1e6).toFixed(2)}M
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
