import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { BarChart2, Users, TrendingUp, ShieldCheck, ArrowUpRight, Plus } from 'lucide-react'
import axios from 'axios'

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

function DashboardSkeleton({ waking, attempt }: { waking: boolean; attempt: number }) {
  return (
    <div className="space-y-6" aria-label="Loading dashboard">
      {waking && (
        <div className="card border-[#C7D2FE] bg-[#EEF2FF]/70 px-4 py-3 flex items-center gap-3 text-sm text-[#3730A3]">
          <span className="h-2.5 w-2.5 rounded-full bg-[#4F46E5] animate-pulse shrink-0" />
          <span>
            <strong className="font-semibold">Waking the planner…</strong> Free-tier server spins up in ~30–60s on first load (retrying silently, attempt {attempt}).
          </span>
        </div>
      )}
      <div className="space-y-2">
        <div className="skeleton h-8 w-44" />
        <div className="skeleton h-4 w-72" />
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="card p-5 space-y-3">
            <div className="skeleton h-3 w-24" />
            <div className="skeleton h-7 w-28" />
          </div>
        ))}
      </div>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {[0, 1].map((i) => (
          <div key={i} className="card space-y-3">
            <div className="skeleton h-5 w-40 mb-2" />
            <div className="skeleton h-14 w-full" />
            <div className="skeleton h-14 w-full" />
            <div className="skeleton h-14 w-full" />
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
  const [waking, setWaking] = useState(false)
  const [attempt, setAttempt] = useState(1)
  const [loadError, setLoadError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    const wakeTimer = window.setTimeout(() => {
      if (!cancelled) setWaking(true)
    }, 1800)
    fetchData(() => cancelled).finally(() => window.clearTimeout(wakeTimer))
    return () => {
      cancelled = true
      window.clearTimeout(wakeTimer)
    }
  }, [])

  const fetchData = async (isCancelled: () => boolean = () => false) => {
    setLoadError(null)
    const maxAttempts = 8
    for (let i = 1; i <= maxAttempts; i++) {
      if (isCancelled()) return
      setAttempt(i)
      try {
        const [statsRes, briefsRes, plansRes] = await Promise.all([
          axios.get('/api/stats', { timeout: 15000 }),
          axios.get('/api/briefs', { timeout: 15000 }),
          axios.get('/api/plans', { timeout: 15000 }),
        ])
        if (isCancelled()) return
        setStats(statsRes.data)
        setBriefs(briefsRes.data)
        setPlans(plansRes.data)
        setWaking(false)
        try {
          const ev = await axios.get('/api/evaluation', { timeout: 15000 })
          if (!isCancelled()) setEvalRes(ev.data)
        } catch {
          if (!isCancelled()) setEvalRes(null)
        }
        if (!isCancelled()) setLoading(false)
        return
      } catch (error) {
        if (i === maxAttempts) {
          console.error('Failed to fetch dashboard data:', error)
          if (!isCancelled()) {
            setWaking(false)
            setLoadError('The API did not respond after retrying. Please wait a few seconds and try again.')
            setLoading(false)
          }
          return
        }
        if (!isCancelled()) setWaking(true)
        await new Promise((r) => window.setTimeout(r, Math.min(6000, 1500 * i)))
      }
    }
  }

  if (loading) return <DashboardSkeleton waking={waking} attempt={attempt} />

  if (loadError) {
    return (
      <div className="card max-w-lg mx-auto my-12 p-6 text-center space-y-3">
        <h2 className="font-display text-lg font-bold text-[#0F172A]">API is still starting up</h2>
        <p className="text-sm text-[#64748B]">{loadError}</p>
        <button
          onClick={() => { setLoading(true); setWaking(true); fetchData() }}
          className="btn-primary text-sm px-4 py-2"
        >
          Retry connection
        </button>
      </div>
    )
  }

  const kpis = [
    {
      label: 'Creators Indexed',
      value: stats.creators?.toLocaleString() || '500',
      sub: `${stats.unseen_creators ?? 50} held-out unseen`,
      icon: <Users className="w-4 h-4 text-[#64748B]" />,
    },
    {
      label: 'Historical Posts',
      value: stats.posts?.toLocaleString() || '120,502',
      sub: 'YouNiverse CC-BY-4.0',
      icon: <BarChart2 className="w-4 h-4 text-[#64748B]" />,
    },
    {
      label: 'Topic-Week Rows',
      value: stats.topics?.toLocaleString() || '235,868',
      sub: 'Frozen 200-topic pool',
      icon: <TrendingUp className="w-4 h-4 text-[#64748B]" />,
    },
    {
      label: 'Default Plan Budget',
      value: '₹10,00,000',
      sub: 'Hard rate-card limits active',
      icon: <ShieldCheck className="w-4 h-4 text-[#059669]" />,
    },
  ]

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 animate-fade-up">
        <div>
          <h1 className="text-[28px] font-bold tracking-tight text-[#0F172A]">Overview</h1>
          <p className="text-sm text-[#64748B] mt-0.5">
            Audit-ready creator budget allocation powered by three leak-free ML agents
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <Link to="/plan/latest" className="btn-secondary gap-1.5">
            Latest Plan
            <ArrowUpRight className="w-4 h-4 text-[#64748B]" />
          </Link>
          <Link to="/brief" className="btn-primary gap-1.5">
            <Plus className="w-4 h-4" />
            Create Brief
          </Link>
        </div>
      </div>

      {/* KPI Verdict Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {kpis.map((k, i) => (
          <div
            key={k.label}
            className="card p-5 animate-fade-up"
            style={{ animationDelay: `${i * 45}ms` }}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="label-xs">{k.label}</span>
              {k.icon}
            </div>
            <p className="font-display text-[26px] font-bold text-[#0F172A] mt-2 leading-none tabular-nums">
              {k.value}
            </p>
            <p className="text-xs text-[#64748B] mt-2">{k.sub}</p>
          </div>
        ))}
      </div>

      {/* Verified Appendix Scorecard Strip */}
      {evalRes && (
        <div className="card p-5 animate-fade-up" style={{ animationDelay: '160ms' }}>
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div className="flex items-center gap-2.5">
              <h2 className="text-sm font-semibold text-[#0F172A]">Verified Appendix Evaluation</h2>
              <span className="badge-success">Zero Leakage · Real Audit</span>
            </div>
            <span className="text-xs text-[#64748B] font-mono">
              seed=42 · 5 weekly dates
            </span>
          </div>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 divide-y lg:divide-y-0 lg:divide-x divide-[#E2E8F0]">
            <div className="pt-2 lg:pt-0 lg:pr-4">
              <p className="label-xs">80% Split-CQR Coverage</p>
              <p className="font-display text-xl font-bold text-[#0F172A] mt-1 tabular-nums">
                {(evalRes.influencer_intel.combined_test_coverage_80 * 100).toFixed(1)}%
              </p>
              <p className="text-xs text-[#065F46] mt-0.5 tabular-nums">
                Width {evalRes.influencer_intel.combined_test_width.toFixed(2)} vs {evalRes.influencer_intel.baseline_interval_width.toFixed(2)}
              </p>
            </div>
            <div className="pt-3 lg:pt-0 lg:px-4">
              <p className="label-xs">Trend Scout (Top-10)</p>
              <p className="font-display text-xl font-bold text-[#0F172A] mt-1 tabular-nums">
                {evalRes.trend_scout.avg_model_hits.toFixed(2)} / 10
              </p>
              <p className="text-xs text-[#065F46] mt-0.5 tabular-nums">
                vs {evalRes.trend_scout.avg_last_month_hits.toFixed(2)} last mo · 2.00 rand
              </p>
            </div>
            <div className="pt-3 lg:pt-0 lg:px-4">
              <p className="label-xs">Campaign Auditor</p>
              <p className="font-display text-xl font-bold text-[#0F172A] mt-1 tabular-nums">
                {evalRes.campaign_auditor.avg_caught_total.toFixed(2)} / 10
              </p>
              <p className="text-xs text-[#065F46] mt-0.5 tabular-nums">
                vs {evalRes.campaign_auditor.baseline_avg_caught_total.toFixed(2)} jump rule
              </p>
            </div>
            <div className="pt-3 lg:pt-0 lg:pl-4">
              <p className="label-xs">5-Date Plan Views</p>
              <p className="font-display text-xl font-bold text-[#4F46E5] mt-1 tabular-nums">
                {(evalRes.spending_plan.totals.full_agents / 1e6).toFixed(2)}M
              </p>
              <p className="text-xs text-[#065F46] mt-0.5 tabular-nums">
                +{(((evalRes.spending_plan.totals.full_agents - evalRes.spending_plan.totals.most_followed_baseline) / evalRes.spending_plan.totals.most_followed_baseline) * 100).toFixed(1)}% vs followers
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Briefs + Plans Two-Column Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card p-5 animate-fade-up" style={{ animationDelay: '200ms' }}>
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-base font-semibold text-[#0F172A]">Campaign Briefs</h2>
            <Link to="/brief" className="text-xs font-medium text-[#4F46E5] hover:text-[#4338CA]">
              + New brief
            </Link>
          </div>
          {briefs.length === 0 ? (
            <p className="text-sm text-[#64748B] text-center py-8">
              No briefs created yet. Create your first campaign brief to generate a plan.
            </p>
          ) : (
            <div className="space-y-2.5 max-h-80 overflow-y-auto pr-1">
              {briefs.slice(0, 6).map((brief) => (
                <Link
                  key={brief.id}
                  to={`/brief?brief_id=${brief.id}`}
                  className="block p-3.5 row-card"
                >
                  <div className="flex items-center justify-between gap-3">
                    <div className="min-w-0">
                      <p className="text-sm font-medium text-[#0F172A] truncate">{brief.name}</p>
                      <p className="text-xs text-[#64748B] mt-0.5">
                        {brief.brand} · {brief.goal}
                      </p>
                    </div>
                    <div className="text-right shrink-0">
                      <p className="text-sm font-semibold text-[#0F172A] tabular-nums">
                        ₹{brief.budget.toLocaleString('en-IN')}
                      </p>
                      <p className="text-[11px] text-[#94A3B8] mt-0.5 tabular-nums">
                        {new Date(brief.created_at).toLocaleDateString()}
                      </p>
                    </div>
                  </div>
                </Link>
              ))}
            </div>
          )}
        </div>

        <div className="card p-5 animate-fade-up" style={{ animationDelay: '240ms' }}>
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-base font-semibold text-[#0F172A]">Recent Spending Plans</h2>
            <span className="text-xs text-[#64748B] tabular-nums">{plans.length} saved</span>
          </div>
          {plans.length === 0 ? (
            <p className="text-sm text-[#64748B] text-center py-8">
              No plans generated yet. Select a brief and generate a plan.
            </p>
          ) : (
            <div className="space-y-2.5">
              {plans.slice(0, 5).map((plan) => {
                const allocated = plan.allocated_budget || 0
                const total = plan.total_budget || 0
                const pct = total > 0 ? Math.min(100, Math.round((allocated / total) * 100)) : 0
                const isApproved = plan.status === 'approved'
                return (
                  <Link
                    key={plan.id}
                    to={`/plan/${plan.id}`}
                    className="block p-3.5 row-card"
                  >
                    <div className="flex items-center justify-between gap-3">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-semibold text-[#0F172A] tabular-nums">
                          Plan #{plan.id}
                        </span>
                        <span className={isApproved ? 'badge-success' : 'badge-neutral'}>
                          {plan.status}
                        </span>
                      </div>
                      <p className="text-sm font-semibold text-[#0F172A] tabular-nums">
                        ₹{allocated.toLocaleString('en-IN')}
                        <span className="text-[#94A3B8] font-normal"> / ₹{total.toLocaleString('en-IN')}</span>
                      </p>
                    </div>
                    <div className="mt-2.5 flex items-center gap-2.5">
                      <div className="budget-bar-track h-1.5 flex-1 rounded-full">
                        <div
                          className="budget-bar-fill h-full rounded-full animate-bar-grow"
                          style={{ width: `${pct}%`, backgroundColor: isApproved ? '#059669' : '#4F46E5' }}
                        />
                      </div>
                      <span className="text-[11px] font-medium text-[#64748B] tabular-nums w-8 text-right">
                        {pct}%
                      </span>
                    </div>
                    <div className="flex items-center justify-between mt-1.5 text-[11px] text-[#94A3B8]">
                      <span>Brief #{plan.brief_id}</span>
                      <span className="tabular-nums">{new Date(plan.created_at).toLocaleDateString()}</span>
                    </div>
                  </Link>
                )
              })}
            </div>
          )}
        </div>
      </div>

      {/* Three-Agent Pipeline Summary */}
      <div className="card p-5 animate-fade-up" style={{ animationDelay: '280ms' }}>
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-base font-semibold text-[#0F172A]">Multi-Agent Architecture</h2>
          <span className="text-xs text-[#64748B]">ML produces every number · LLM explains &amp; parses</span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="p-4 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]">
            <div className="flex items-center gap-2 mb-2">
              <span className="h-7 w-7 rounded-md bg-[#EEF2FF] text-[#4F46E5] flex items-center justify-center">
                <TrendingUp className="w-4 h-4" />
              </span>
              <h3 className="text-sm font-semibold text-[#0F172A]">1. Trend Scout</h3>
            </div>
            <p className="text-xs text-[#475569] leading-relaxed">
              Supervised HGBR + Ridge forecaster predicting 4-week growth on a frozen 200-topic pre-test pool.
            </p>
          </div>
          <div className="p-4 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]">
            <div className="flex items-center gap-2 mb-2">
              <span className="h-7 w-7 rounded-md bg-[#ECFDF5] text-[#059669] flex items-center justify-center">
                <BarChart2 className="w-4 h-4" />
              </span>
              <h3 className="text-sm font-semibold text-[#0F172A]">2. Influencer Intel</h3>
            </div>
            <p className="text-xs text-[#475569] leading-relaxed">
              Leak-free HGBR + Huber ensemble (66 features) with Split-CQR calibrated 80% prediction intervals.
            </p>
          </div>
          <div className="p-4 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]">
            <div className="flex items-center gap-2 mb-2">
              <span className="h-7 w-7 rounded-md bg-[#FFFBEB] text-[#B45309] flex items-center justify-center">
                <ShieldCheck className="w-4 h-4" />
              </span>
              <h3 className="text-sm font-semibold text-[#0F172A]">3. Campaign Auditor</h3>
            </div>
            <p className="text-xs text-[#475569] leading-relaxed">
              Boxcar LLR spike pulses, p90/p95 cadence gaps, and continuous TF-IDF cosine topic-swap detection.
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}
