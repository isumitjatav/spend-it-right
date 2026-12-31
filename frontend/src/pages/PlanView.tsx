import { useEffect, useState } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import {
  ArrowLeft, Users, TrendingUp, AlertCircle, ChevronDown, ChevronUp,
  MessageSquare, Loader2, Download, RefreshCw, CheckCircle, Scale, ShieldAlert
} from 'lucide-react'
import axios from 'axios'

interface Allocation {
  creator_id: number
  username: string
  category: string
  follower_count: number
  num_posts: number
  amount: number
  expected_low: number
  expected_high: number
  expected_median: number
  rank: number
  reasoning: string
}

interface Disagreement {
  creator: string
  type: string
  trend_signal: string
  intel_signal: string
  auditor_signal: string
  resolution: string
  winner: string
  reason: string
}

interface Plan {
  id: number
  brief_id: number
  plan_date: string
  total_budget: number
  allocated_budget: number
  status: string
  reasoning: string
  agent_outputs: any
  allocations: Allocation[]
  rejected_creators: any[]
  disagreements?: Disagreement[]
  constraints?: Record<string, any>
  agent_contributions: any
  what_would_change: string[]
  llm_cost_usd?: number
  llm_model?: string
  latency_ms?: number
}

interface FollowupResponse {
  question: string
  answer: string
  switchedToPlanId?: number
}

const QUICK_PROMPTS = [
  'Cut budget to ₹6,00,000',
  'Max 1 mega creator',
  'Max 2 posts per creator',
  'What would change the plan?',
  'Explain key disagreements',
]

function PlanSkeleton() {
  return (
    <div className="space-y-6" aria-label="Loading spending plan">
      <div className="flex items-center justify-between gap-4">
        <div className="space-y-2">
          <div className="skeleton h-8 w-56" />
          <div className="skeleton h-4 w-80" />
        </div>
        <div className="flex gap-2">
          <div className="skeleton h-9 w-28" />
          <div className="skeleton h-9 w-28" />
        </div>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="card p-5 space-y-3">
            <div className="skeleton h-3 w-24" />
            <div className="skeleton h-7 w-28" />
          </div>
        ))}
      </div>
      <div className="card space-y-3">
        {[0, 1, 2, 3, 4].map((i) => (
          <div key={i} className="skeleton h-11 w-full" />
        ))}
      </div>
    </div>
  )
}

function formatApiError(err: any, fallback: string): string {
  const detail = err?.response?.data?.detail
  if (Array.isArray(detail)) {
    return detail.map((d: any) => d?.msg || String(d)).join('; ')
  }
  if (typeof detail === 'string' && detail.trim()) return detail
  if (detail && typeof detail === 'object') return JSON.stringify(detail)
  return fallback
}

export function PlanView() {
  const { planId } = useParams<{ planId: string }>()
  const navigate = useNavigate()

  const [plan, setPlan] = useState<Plan | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [updateBanner, setUpdateBanner] = useState<string | null>(null)
  const [expandedReasoning, setExpandedReasoning] = useState(false)
  const [followupQuestion, setFollowupQuestion] = useState('')
  const [followupLoading, setFollowupLoading] = useState(false)
  const [followupHistory, setFollowupHistory] = useState<FollowupResponse[]>([])

  useEffect(() => {
    if (!planId || planId === 'latest') {
      fetchLatestPlan()
      return
    }
    const parsedId = Number(planId)
    if (!Number.isInteger(parsedId) || parsedId <= 0) {
      setError(`Invalid plan ID "${planId}". Please open a plan from the dashboard.`)
      setLoading(false)
      return
    }
    fetchPlan(parsedId)
  }, [planId])

  const fetchPlan = async (id: number) => {
    setLoading(true)
    setError(null)
    try {
      const res = await axios.get(`/api/plans/${id}`)
      setPlan(res.data)
    } catch (err: any) {
      setError(formatApiError(err, 'Failed to load plan'))
    } finally {
      setLoading(false)
    }
  }

  const fetchLatestPlan = async () => {
    try {
      const res = await axios.get('/api/plans')
      if (res.data.length > 0) {
        const planRes = await axios.get(`/api/plans/${res.data[0].id}`)
        setPlan(planRes.data)
      } else {
        setError('No plans found. Create a brief and generate a plan first.')
      }
    } catch (err: any) {
      setError(formatApiError(err, 'Failed to load plans'))
    } finally {
      setLoading(false)
    }
  }

  const submitFollowup = async (q: string) => {
    if (!q.trim() || !plan) return
    setFollowupLoading(true)
    setUpdateBanner(null)
    setActionError(null)
    const prevCount = plan.allocations.length
    const prevSpend = plan.allocated_budget
    const prevMedian = plan.allocations.reduce((s, a) => s + a.expected_median, 0)
    try {
      const res = await axios.post(`/api/plans/${plan.id}/followup`, { question: q })
      const updated: Plan | null = res.data.updated_plan || null
      setFollowupHistory(prev => [
        ...prev,
        { question: q, answer: res.data.answer, switchedToPlanId: updated?.id },
      ])
      setFollowupQuestion('')
      if (updated) {
        const newMedian = updated.allocations.reduce((s, a) => s + a.expected_median, 0)
        const dCount = updated.allocations.length - prevCount
        const dSpend = updated.allocated_budget - prevSpend
        const dMedian = newMedian - prevMedian
        const sgn = (n: number) => (n > 0 ? '+' : n < 0 ? '−' : '±')
        setPlan(updated)
        setUpdateBanner(
          `Updated to Plan #${updated.id}: ${sgn(dCount)}${Math.abs(dCount)} creators · ` +
          `${sgn(dSpend)}₹${Math.abs(Math.round(dSpend)).toLocaleString('en-IN')} spend · ` +
          `${sgn(dMedian)}${Math.abs(Math.round(dMedian)).toLocaleString('en-IN')} median views`
        )
        navigate(`/plan/${updated.id}`, { replace: true })
      }
    } catch (err: any) {
      setActionError(formatApiError(err, 'Failed to process follow-up'))
    } finally {
      setFollowupLoading(false)
    }
  }

  const handleFollowup = async (e: React.FormEvent) => {
    e.preventDefault()
    await submitFollowup(followupQuestion)
  }

  const handleApprove = async () => {
    if (!plan) return
    try {
      const res = await axios.post(`/api/plans/${plan.id}/approve`)
      setPlan({ ...plan, status: res.data.status })
    } catch (err: any) {
      setActionError(formatApiError(err, 'Failed to approve plan'))
    }
  }

  const handleRegenerate = async () => {
    if (!plan) return
    setLoading(true)
    setActionError(null)
    try {
      const res = await axios.post('/api/plans/generate', {
        brief_id: plan.brief_id,
        plan_date: plan.plan_date,
        budget: plan.total_budget,
        constraints: plan.constraints,
      })
      if (res.data.plan) {
        setPlan(res.data.plan)
        navigate(`/plan/${res.data.plan.id}`, { replace: true })
      }
    } catch (err: any) {
      setActionError(formatApiError(err, 'Failed to regenerate plan'))
    } finally {
      setLoading(false)
    }
  }

  if (loading) return <PlanSkeleton />

  if (error || !plan) {
    return (
      <div className="card max-w-lg mx-auto text-center py-12 animate-fade-up">
        <AlertCircle className="w-10 h-10 text-[#991B1B] mx-auto mb-3" />
        <h2 className="text-lg font-semibold text-[#0F172A]">Unable to Load Plan</h2>
        <p className="text-[#64748B] mt-1.5 text-sm">{error || 'Plan not found'}</p>
        <button onClick={() => navigate('/')} className="btn-primary mt-5">Back to Overview</button>
      </div>
    )
  }

  const fmtINR = (n: number) => `₹${Math.round(n).toLocaleString('en-IN')}`
  const fmtNum = (n: number) => Math.round(n).toLocaleString('en-IN')
  const totalExpectedViews = plan.allocations.reduce((s, a) => s + a.expected_median, 0)
  const totalExpectedLow = plan.allocations.reduce((s, a) => s + a.expected_low, 0)
  const totalExpectedHigh = plan.allocations.reduce((s, a) => s + a.expected_high, 0)
  const utilizationPct = plan.total_budget > 0 ? Math.min(100, Math.round((plan.allocated_budget / plan.total_budget) * 100)) : 0
  const unspentBuffer = Math.max(0, plan.total_budget - plan.allocated_budget)
  const disagreements: Disagreement[] = plan.disagreements || plan.agent_contributions?.disagreements || []
  // Log10 scale keeps both mega and micro creator 80% Split-CQR intervals legible and honest
  const gMin = plan.allocations.length
    ? Math.max(100, Math.min(...plan.allocations.map(a => Math.max(1, a.expected_low))))
    : 100
  const gMax = plan.allocations.length
    ? Math.max(gMin * 10, ...plan.allocations.map(a => Math.max(1, a.expected_high)))
    : gMin * 10
  const logPos = (v: number) => {
    const lo = Math.log10(gMin)
    const hi = Math.log10(gMax)
    return Math.max(0, Math.min(100, ((Math.log10(Math.max(gMin, v)) - lo) / Math.max(0.01, hi - lo)) * 100))
  }
  const megaUsed = plan.allocations.filter(a => a.follower_count >= 1_000_000).length
  const maxMegaAllowed = plan.constraints?.max_mega ?? 2
  const maxPostsAllowed = plan.constraints?.max_posts_per_creator ?? 3
  const formattedPlanDate = new Date(plan.plan_date).toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })

  return (
    <div className="space-y-6">
      {actionError && (
        <div role="alert" className="card border-[#FECACA] bg-[#FEF2F2] px-4 py-3 flex items-center justify-between gap-3 text-sm text-[#991B1B]">
          <span>{actionError}</span>
          <button onClick={() => setActionError(null)} className="text-xs font-semibold underline shrink-0">Dismiss</button>
        </div>
      )}
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 animate-fade-up">
        <div className="flex items-start gap-3">
          <button onClick={() => navigate('/')} aria-label="Back to Dashboard" className="no-print mt-1 p-2 rounded-lg bg-white border border-[#E2E8F0] text-[#64748B] hover:text-[#0F172A] hover:border-[#CBD5E1] transition-colors">
            <ArrowLeft className="w-4 h-4" />
          </button>
          <div>
            <div className="flex items-center gap-2.5 flex-wrap">
              <h1 className="text-[26px] font-bold tracking-tight text-[#0F172A] tabular-nums">
                Spending Plan #{plan.id}
              </h1>
              <span className={plan.status === 'approved' ? 'badge-success' : 'badge-brand'}>
                {plan.status}
              </span>
              <span className="badge-neutral tabular-nums">Mega {megaUsed}/{maxMegaAllowed}</span>
              <span className="badge-neutral tabular-nums">Max {maxPostsAllowed} posts</span>
            </div>
            <p className="text-xs text-[#64748B] mt-1 tabular-nums">
              Plan date {formattedPlanDate}
              {typeof plan.latency_ms === 'number' && plan.latency_ms > 0 ? ` · Generated in ${(plan.latency_ms / 1000).toFixed(1)}s` : ''}
            </p>
          </div>
        </div>
        <div className="flex flex-wrap gap-2 no-print">
          {plan.status !== 'approved' && (
            <button onClick={handleApprove} className="btn-approve gap-1.5">
              <CheckCircle className="w-4 h-4" /> Approve Plan
            </button>
          )}
          <button onClick={handleRegenerate} disabled={loading} className="btn-secondary gap-1.5">
            <RefreshCw className="w-4 h-4" /> Regenerate
          </button>
          <button onClick={() => window.print()} className="btn-secondary gap-1.5">
            <Download className="w-4 h-4" /> Export PDF
          </button>
        </div>
      </div>

      {updateBanner && (
        <div className="p-3.5 rounded-lg bg-[#ECFDF5] border border-[#A7F3D0] text-[#065F46] text-sm flex items-center gap-2 animate-fade-up">
          <CheckCircle className="w-4 h-4 shrink-0" />
          <span>{updateBanner}</span>
        </div>
      )}

      {/* KPI Verdict Row */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="card p-5">
          <p className="label-xs">Total Budget</p>
          <p className="font-display text-[26px] font-bold text-[#0F172A] mt-2 leading-none tabular-nums">
            {fmtINR(plan.total_budget)}
          </p>
          <p className="text-xs text-[#64748B] mt-2 tabular-nums">Buffer: {fmtINR(unspentBuffer)}</p>
        </div>
        <div className="card p-5">
          <p className="label-xs">Allocated Spend</p>
          <p className="font-display text-[26px] font-bold text-[#0F172A] mt-2 leading-none tabular-nums">
            {fmtINR(plan.allocated_budget)}
          </p>
          <p className="text-xs text-[#065F46] font-medium mt-2 tabular-nums">{utilizationPct}% utilized</p>
        </div>
        <div className="card p-5">
          <p className="label-xs">Creators Backed</p>
          <p className="font-display text-[26px] font-bold text-[#0F172A] mt-2 leading-none tabular-nums">
            {plan.allocations.length}
          </p>
          <p className="text-xs text-[#64748B] mt-2 tabular-nums">Min 4 required</p>
        </div>
        <div className="card p-5">
          <p className="label-xs">Expected Views (Median)</p>
          <p className="font-display text-[26px] font-bold text-[#4F46E5] mt-2 leading-none tabular-nums">
            {fmtNum(totalExpectedViews)}
          </p>
          <p className="text-xs text-[#64748B] mt-2 tabular-nums">
            {fmtNum(totalExpectedLow)} – {fmtNum(totalExpectedHigh)}
          </p>
        </div>
      </div>

      {/* Budget Utilization Bar with Quarter Ticks */}
      <div className="card p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
          <div className="flex items-center gap-2">
            <span className="text-sm font-semibold text-[#0F172A]">Budget Utilization</span>
            <span className="badge-brand tabular-nums">{utilizationPct}%</span>
          </div>
          <span className="text-xs text-[#475569] tabular-nums">
            <strong className="text-[#0F172A]">{fmtINR(plan.allocated_budget)}</strong> allocated · {fmtINR(unspentBuffer)} remaining
          </span>
        </div>
        <div className="relative budget-bar-track h-2.5 rounded-full">
          <div className="budget-bar-fill h-full rounded-full animate-bar-grow" style={{ width: `${utilizationPct}%` }} />
          {[25, 50, 75].map((tick) => (
            <span
              key={tick}
              className="absolute top-0 bottom-0 w-px bg-[#CBD5E1]/90"
              style={{ left: `${tick}%` }}
            />
          ))}
        </div>
      </div>

      {/* Live Re-Planner (recessed subtle inset panel) */}
      <div className="rounded-xl bg-[#F1F5F9] border border-[#CBD5E1] p-5 no-print">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
          <h2 className="text-sm font-semibold text-[#0F172A]">Live Re-Planner &amp; Q&amp;A</h2>
          <span className="badge-neutral">Saves &amp; updates table live</span>
        </div>
        <p className="text-xs text-[#64748B] mb-3">
          Ask about any creator or change a budget/cap rule in plain English.
        </p>

        <form onSubmit={handleFollowup} className="flex gap-2.5 mb-3">
          <input
            type="text"
            value={followupQuestion}
            onChange={(e) => setFollowupQuestion(e.target.value)}
            placeholder='Try: "Cut budget to ₹6,00,000", "Max 1 mega creator", or "Why not @username?"'
            className="input flex-1"
            disabled={followupLoading}
          />
          <button type="submit" disabled={followupLoading || !followupQuestion.trim()} className="btn-primary px-4 gap-1.5 shrink-0">
            {followupLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <MessageSquare className="w-4 h-4" />}
            <span>{followupLoading ? 'Updating…' : 'Apply'}</span>
          </button>
        </form>

        <div className="flex flex-wrap gap-1.5">
          {QUICK_PROMPTS.map((qp) => (
            <button
              key={qp}
              type="button"
              disabled={followupLoading}
              onClick={() => submitFollowup(qp)}
              className="px-2.5 py-1 rounded-md text-xs font-medium bg-white border border-[#CBD5E1] text-[#475569] hover:border-[#4F46E5] hover:text-[#3730A3] transition-colors"
            >
              {qp}
            </button>
          ))}
        </div>

        {followupHistory.length > 0 && (
          <div className="space-y-2.5 mt-4 pt-4 border-t border-[#CBD5E1]">
            {followupHistory.slice().reverse().map((item, i) => (
              <div key={i} className="rounded-lg bg-white border border-[#E2E8F0] p-3.5 space-y-1.5 animate-fade-up">
                <p className="text-xs font-semibold text-[#3730A3]">Q: {item.question}</p>
                <p className="text-sm text-[#334155] whitespace-pre-wrap leading-relaxed">{item.answer}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Stripe-Style Financial Allocations Table + Inline 80% CQR Range Bar */}
      <div className="card p-0 overflow-hidden">
        <div className="px-5 py-4 border-b border-[#E2E8F0] flex items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-[#0F172A]">Allocated Creators</h2>
            <p className="text-xs text-[#64748B]">Sorted by expected median views · Log-scale 80% Split-CQR interval (dot = median)</p>
          </div>
          <span className="badge-neutral tabular-nums">{plan.allocations.length} creators</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-[#F8FAFC] border-b border-[#E2E8F0] text-left text-[11px] font-semibold uppercase tracking-[0.05em] text-[#64748B]">
                <th className="py-3 px-4">#</th>
                <th className="py-3 px-4">Creator</th>
                <th className="py-3 px-4">Category</th>
                <th className="py-3 px-4 text-right">Followers</th>
                <th className="py-3 px-4 text-center">Posts</th>
                <th className="py-3 px-4 text-right">Spend</th>
                <th className="py-3 px-4 min-w-[240px]">80% CQR Expected Views</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F5F9]">
              {plan.allocations.map((alloc) => {
                const loPct = logPos(alloc.expected_low)
                const hiPct = Math.max(loPct + 2, logPos(alloc.expected_high))
                const medPct = Math.max(loPct, Math.min(hiPct, logPos(alloc.expected_median)))
                return (
                  <tr key={alloc.creator_id} className="bg-white hover:bg-[#F8FAFC] transition-colors">
                    <td className="py-3 px-4 font-mono text-xs text-[#64748B] tabular-nums align-top pt-3.5">{alloc.rank}</td>
                    <td className="py-3 px-4 min-w-[280px] max-w-[380px]">
                      <div className="font-medium text-[#0F172A]">@{alloc.username}</div>
                      <div className="text-[11px] text-[#64748B] leading-snug line-clamp-2 mt-0.5" title={alloc.reasoning}>{alloc.reasoning}</div>
                    </td>
                    <td className="py-3 px-4"><span className="badge-neutral">{alloc.category}</span></td>
                    <td className="py-3 px-4 text-right text-[#475569] tabular-nums">{fmtNum(alloc.follower_count)}</td>
                    <td className="py-3 px-4 text-center"><span className="badge-brand tabular-nums">{alloc.num_posts}</span></td>
                    <td className="py-3 px-4 text-right font-semibold text-[#0F172A] tabular-nums">{fmtINR(alloc.amount)}</td>
                    <td className="py-3 px-4 text-[11px] tabular-nums min-w-[240px]">
                      <div className="flex justify-between mb-1.5">
                        <span className="text-[#64748B]">{fmtNum(alloc.expected_low)}</span>
                        <span className="text-[#0F172A] font-semibold">{fmtNum(alloc.expected_median)}</span>
                        <span className="text-[#64748B]">{fmtNum(alloc.expected_high)}</span>
                      </div>
                      <div className="relative h-1.5 rounded-full bg-[#E2E8F0] overflow-visible">
                        <div
                          className="absolute top-0 h-1.5 rounded-full bg-[#C7D2FE] min-w-[6px]"
                          style={{ left: `${loPct}%`, width: `${hiPct - loPct}%` }}
                        />
                        <div
                          className="absolute -top-[3px] w-2.5 h-2.5 rounded-full bg-[#4F46E5] border-2 border-white shadow-sm -translate-x-1/2"
                          style={{ left: `${medPct}%` }}
                        />
                      </div>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Disagreement Settlement Cards (3px amber left border) */}
      {disagreements.length > 0 && (
        <div className="card p-5">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-base font-semibold text-[#0F172A] flex items-center gap-2">
              <Scale className="w-4 h-4 text-[#92400E]" /> Agent Disagreements Settled
            </h2>
            <span className="badge-warn tabular-nums">{disagreements.length} resolved</span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            {disagreements.slice(0, 6).map((d, idx) => (
              <div
                key={idx}
                className="p-4 rounded-lg bg-white border border-[#E2E8F0] border-l-[3px] border-l-[#D97706] space-y-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-[#0F172A]">@{d.creator}</span>
                  <span className="badge-warn">{d.winner} won</span>
                </div>
                <div className="grid grid-cols-3 gap-1.5 text-[11px]">
                  <div className="p-2 rounded-md bg-[#F8FAFC] border border-[#E2E8F0]">
                    <span className="text-[#4F46E5] block font-semibold mb-0.5">Trend</span>
                    <span className="text-[#475569]">{d.trend_signal}</span>
                  </div>
                  <div className="p-2 rounded-md bg-[#F8FAFC] border border-[#E2E8F0]">
                    <span className="text-[#059669] block font-semibold mb-0.5">Intel</span>
                    <span className="text-[#475569]">{d.intel_signal}</span>
                  </div>
                  <div className="p-2 rounded-md bg-[#F8FAFC] border border-[#E2E8F0]">
                    <span className="text-[#991B1B] block font-semibold mb-0.5">Auditor</span>
                    <span className="text-[#475569]">{d.auditor_signal}</span>
                  </div>
                </div>
                <p className="text-xs text-[#475569] leading-relaxed">{d.reason}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Rejected + What Would Change */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card p-5">
          <h2 className="text-base font-semibold text-[#0F172A] mb-3.5 flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-[#991B1B]" /> Strongest Rejected Candidates
          </h2>
          {(plan.rejected_creators || []).length === 0 ? (
            <p className="text-sm text-[#64748B] text-center py-6">No strong candidates rejected</p>
          ) : (
            <div className="space-y-2">
              {(plan.rejected_creators || []).slice(0, 8).map((r, i) => (
                <div key={i} className="p-3 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0] space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium text-[#0F172A]">@{r.username}</span>
                    {r.predicted_views ? (
                      <span className="text-xs font-mono text-[#64748B] tabular-nums">~{fmtNum(r.predicted_views)} views</span>
                    ) : null}
                  </div>
                  <span className="badge-danger">{r.reason}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card p-5">
          <h2 className="text-base font-semibold text-[#0F172A] mb-3.5">What Would Change This Plan</h2>
          {(plan.what_would_change || []).length === 0 ? (
            <p className="text-sm text-[#64748B] text-center py-6">Plan is stable under current constraints</p>
          ) : (
            <ul className="space-y-2">
              {(plan.what_would_change || []).map((item, i) => (
                <li key={i} className="flex items-start gap-2.5 text-sm text-[#334155] p-3 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]">
                  <TrendingUp className="w-4 h-4 text-[#4F46E5] shrink-0 mt-0.5" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {/* Collapsible Executive Rationale */}
      <div className="card p-5">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-base font-semibold text-[#0F172A]">Executive Rationale &amp; Evidence Log</h2>
          <button onClick={() => setExpandedReasoning(!expandedReasoning)} className="no-print text-xs font-medium text-[#4F46E5] hover:text-[#4338CA] flex items-center gap-1">
            {expandedReasoning ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            {expandedReasoning ? 'Collapse' : 'Expand'}
          </button>
        </div>
        <div className={`${expandedReasoning ? 'max-h-none' : 'max-h-44'} overflow-hidden whitespace-pre-wrap text-xs text-[#334155] leading-relaxed font-mono bg-[#F8FAFC] border border-[#E2E8F0] rounded-lg p-4`}>
          {plan.reasoning}
        </div>
      </div>

      {/* Deployed Stack Footer (includes transparent LLM cost & mode metadata) */}
      {plan.agent_contributions && (
        <div className="card p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3.5">
            <h2 className="text-sm font-semibold text-[#0F172A]">Deployed Model Stack</h2>
            <span className="text-[11px] font-mono text-[#64748B] tabular-nums">
              {plan.llm_model || 'template-fallback'}
              {typeof plan.llm_cost_usd === 'number' ? ` · $${plan.llm_cost_usd.toFixed(5)}/plan` : ''}
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            <div className="p-3.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]">
              <h3 className="font-semibold text-[#0F172A] mb-1 flex items-center gap-1.5">
                <TrendingUp className="w-3.5 h-3.5 text-[#4F46E5]" /> Trend Scout
              </h3>
              <p className="text-[#64748B] mb-1">{plan.agent_contributions.trend_scout?.method || 'Supervised HGBR + Ridge'}</p>
              <p className="text-[#334155]">
                Top: {plan.agent_contributions.trend_scout?.top_topics?.slice(0, 3).map((t: any) => t.topic).join(', ') || 'N/A'}
              </p>
            </div>
            <div className="p-3.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]">
              <h3 className="font-semibold text-[#0F172A] mb-1 flex items-center gap-1.5">
                <Users className="w-3.5 h-3.5 text-[#059669]" /> Influencer Intel
              </h3>
              <p className="text-[#64748B] mb-1">{plan.agent_contributions.influencer_intel?.model || 'HGBR + Huber + Split-CQR'}</p>
              <p className="text-[#334155] tabular-nums">Scored: {plan.agent_contributions.influencer_intel?.predictions_count || 0} creators</p>
            </div>
            <div className="p-3.5 rounded-lg bg-[#F8FAFC] border border-[#E2E8F0]">
              <h3 className="font-semibold text-[#0F172A] mb-1 flex items-center gap-1.5">
                <AlertCircle className="w-3.5 h-3.5 text-[#B45309]" /> Campaign Auditor
              </h3>
              <p className="text-[#64748B] mb-1">{plan.agent_contributions.campaign_auditor?.method || 'Boxcar LLR + p90/p95 gap + TF-IDF swap'}</p>
              <p className="text-[#334155] tabular-nums">
                Flagged: {plan.agent_contributions.campaign_auditor?.flagged_count || 0} · {plan.agent_contributions.campaign_auditor?.anomaly_types?.join(', ') || 'None'}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
