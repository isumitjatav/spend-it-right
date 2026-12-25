import { useEffect, useState } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { ArrowLeft, Users, TrendingUp, AlertCircle, ChevronDown, ChevronUp, MessageSquare, Loader2, Download, RefreshCw, CheckCircle } from 'lucide-react'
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
  agent_contributions: any
  what_would_change: string[]
  llm_cost_usd?: number
  llm_model?: string
  latency_ms?: number
}

interface FollowupResponse {
  question: string
  answer: string
}

function PlanSkeleton() {
  return (
    <div className="space-y-8" aria-label="Loading spending plan">
      <div className="flex items-center justify-between gap-4">
        <div className="space-y-2.5">
          <div className="skeleton h-8 w-56" />
          <div className="skeleton h-4 w-80" />
        </div>
        <div className="flex gap-3">
          <div className="skeleton h-10 w-28" />
          <div className="skeleton h-10 w-28" />
        </div>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="card space-y-3">
            <div className="skeleton h-3.5 w-24" />
            <div className="skeleton h-8 w-32" />
          </div>
        ))}
      </div>
      <div className="card space-y-3">
        <div className="skeleton h-4 w-48" />
        <div className="skeleton h-3 w-full rounded-full" />
      </div>
      <div className="card space-y-3">
        <div className="skeleton h-5 w-40 mb-2" />
        {[0, 1, 2, 3, 4].map((i) => (
          <div key={i} className="skeleton h-12 w-full" />
        ))}
      </div>
    </div>
  )
}

export function PlanView() {
  const { planId } = useParams<{ planId: string }>()
  const navigate = useNavigate()

  const [plan, setPlan] = useState<Plan | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [expandedReasoning, setExpandedReasoning] = useState(false)
  const [followupQuestion, setFollowupQuestion] = useState('')
  const [followupLoading, setFollowupLoading] = useState(false)
  const [followupHistory, setFollowupHistory] = useState<FollowupResponse[]>([])

  useEffect(() => {
    if (planId && planId !== 'latest') {
      fetchPlan(parseInt(planId))
    } else {
      fetchLatestPlan()
    }
  }, [planId])

  const fetchPlan = async (id: number) => {
    try {
      const res = await axios.get(`/api/plans/${id}`)
      setPlan(res.data)
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to load plan')
    } finally {
      setLoading(false)
    }
  }

  const fetchLatestPlan = async () => {
    try {
      const res = await axios.get('/api/plans')
      if (res.data.length > 0) {
        const latestId = res.data[0].id
        const planRes = await axios.get(`/api/plans/${latestId}`)
        setPlan(planRes.data)
      } else {
        setError('No plans found. Create a brief and generate a plan first.')
      }
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to load plans')
    } finally {
      setLoading(false)
    }
  }

  const handleFollowup = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!followupQuestion.trim() || !plan) return

    setFollowupLoading(true)
    try {
      const res = await axios.post(`/api/plans/${plan.id}/followup`, { question: followupQuestion })
      setFollowupHistory(prev => [...prev, { question: followupQuestion, answer: res.data.answer }])
      setFollowupQuestion('')
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to get answer')
    } finally {
      setFollowupLoading(false)
    }
  }

  const handleApprove = async () => {
    if (!plan) return
    try {
      const res = await axios.post(`/api/plans/${plan.id}/approve`)
      setPlan({ ...plan, status: res.data.status })
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to approve plan')
    }
  }

  const handleRegenerate = async () => {
    if (!plan) return
    setLoading(true)
    try {
      const res = await axios.post('/api/plans/generate', {
        brief_id: plan.brief_id,
        plan_date: plan.plan_date,
        budget: plan.total_budget,
      })
      if (res.data.plan) {
        setPlan(res.data.plan)
      }
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to regenerate')
    } finally {
      setLoading(false)
    }
  }

  if (loading) {
    return <PlanSkeleton />
  }

  if (error || !plan) {
    return (
      <div className="card max-w-lg mx-auto text-center py-14 animate-fade-up">
        <AlertCircle className="w-14 h-14 text-rose-400 mx-auto mb-4" />
        <h2 className="text-xl font-semibold text-zinc-100">Unable to Load Plan</h2>
        <p className="text-zinc-400 mt-2 text-sm">{error || 'Plan not found'}</p>
        <button onClick={() => navigate('/')} className="btn-cyan mt-5">Back to Dashboard</button>
      </div>
    )
  }

  const formatCurrency = (n: number) => `₹${n.toLocaleString()}`
  const formatNumber = (n: number) => n.toLocaleString()

  const totalExpectedViews = plan.allocations.reduce((sum, a) => sum + a.expected_median, 0)
  const utilizationPct = plan.total_budget > 0
    ? Math.min(100, Math.round((plan.allocated_budget / plan.total_budget) * 100))
    : 0
  const unspentBuffer = Math.max(0, plan.total_budget - plan.allocated_budget)

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center gap-4 animate-fade-up">
        <button
          onClick={() => navigate(-1)}
          className="no-print p-2 rounded-xl bg-white/[0.04] border border-white/10 text-zinc-400 hover:text-zinc-100 hover:border-white/20 transition-colors"
        >
          <ArrowLeft className="w-5 h-5" />
        </button>
        <div>
          <div className="flex items-center gap-3">
            <h2 className="text-3xl font-bold tracking-tight text-zinc-100">
              Spending Plan #{plan.id}
            </h2>
            <span className={plan.status === 'approved' ? 'badge-green' : 'badge-blue'}>
              {plan.status}
            </span>
          </div>
          <p className="text-zinc-400 text-sm mt-1 tabular-nums">
            Generated {new Date(plan.plan_date).toLocaleDateString()} • Status: {plan.status}
            {typeof plan.latency_ms === 'number' ? ` • ${Math.round(plan.latency_ms)} ms` : ''}
            {typeof plan.llm_cost_usd === 'number' ? ` • Cost: $${plan.llm_cost_usd.toFixed(4)} (${plan.llm_model || 'fallback'})` : ''}
          </p>
        </div>
        <div className="ml-auto flex flex-wrap gap-2.5 no-print">
          {plan.status !== 'approved' && (
            <button onClick={handleApprove} className="btn-primary gap-2">
              <CheckCircle className="w-4 h-4" />
              Approve Plan
            </button>
          )}
          <button onClick={handleRegenerate} disabled={loading} className="btn-secondary gap-2">
            <RefreshCw className="w-4 h-4" />
            Regenerate
          </button>
          <button onClick={() => window.print()} className="btn-secondary gap-2">
            <Download className="w-4 h-4" />
            Print / PDF
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
        <div className="card glass-hover animate-fade-up" style={{ animationDelay: '0ms' }}>
          <p className="text-xs font-medium uppercase tracking-wider text-zinc-400">Total Budget</p>
          <p className="text-3xl font-bold text-zinc-100 mt-2 tabular-nums">{formatCurrency(plan.total_budget)}</p>
        </div>
        <div className="card glass-hover-emerald animate-fade-up" style={{ animationDelay: '75ms' }}>
          <p className="text-xs font-medium uppercase tracking-wider text-zinc-400">Allocated</p>
          <p className="text-3xl font-bold text-emerald-400 mt-2 tabular-nums">{formatCurrency(plan.allocated_budget)}</p>
        </div>
        <div className="card glass-hover animate-fade-up" style={{ animationDelay: '150ms' }}>
          <p className="text-xs font-medium uppercase tracking-wider text-zinc-400">Creators Selected</p>
          <p className="text-3xl font-bold text-zinc-100 mt-2 tabular-nums">{plan.allocations.length}</p>
        </div>
        <div className="card glass-hover animate-fade-up" style={{ animationDelay: '225ms' }}>
          <p className="text-xs font-medium uppercase tracking-wider text-zinc-400">Expected Views</p>
          <p className="text-3xl font-bold text-[#00d9ff] mt-2 tabular-nums">{formatNumber(totalExpectedViews)}</p>
        </div>
      </div>

      {/* Smooth Budget Utilization Progress Bar */}
      <div className="card py-5 animate-fade-up" style={{ animationDelay: '260ms' }}>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
          <div className="flex items-center gap-2.5">
            <span className="text-sm font-semibold text-zinc-100">Budget Utilization</span>
            <span className="badge-blue tabular-nums">{utilizationPct}%</span>
          </div>
          <span className="text-sm text-zinc-300 tabular-nums">
            <span className="text-emerald-400 font-semibold">{formatCurrency(plan.allocated_budget)}</span>
            {' / '}
            {formatCurrency(plan.total_budget)}
            <span className="text-zinc-500 ml-2">(Buffer: {formatCurrency(unspentBuffer)})</span>
          </span>
        </div>
        <div className="budget-bar-track h-3 rounded-full">
          <div
            className="budget-bar-fill h-full rounded-full animate-bar-grow"
            style={{ width: `${utilizationPct}%` }}
          />
        </div>
      </div>

      <div className="card animate-fade-up" style={{ animationDelay: '300ms' }}>
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold text-zinc-100">Allocated Creators</h3>
          <span className="badge-blue tabular-nums">{plan.allocations.length} creators</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr className="border-b border-white/10 text-left text-xs uppercase tracking-wider text-zinc-400">
                <th className="pb-3 px-4">Rank</th>
                <th className="pb-3 px-4">Creator</th>
                <th className="pb-3 px-4">Category</th>
                <th className="pb-3 px-4">Followers</th>
                <th className="pb-3 px-4 text-center">Posts</th>
                <th className="pb-3 px-4">Amount</th>
                <th className="pb-3 px-4">Expected Views (Low-Med-High)</th>
              </tr>
            </thead>
            <tbody>
              {plan.allocations.map((alloc) => (
                <tr
                  key={alloc.creator_id}
                  className="border-b border-white/[0.06] hover:bg-white/[0.04] transition-colors"
                >
                  <td className="py-4 px-4 font-semibold text-[#00d9ff] tabular-nums">#{alloc.rank}</td>
                  <td className="py-4 px-4">
                    <div className="font-medium text-zinc-100">@{alloc.username}</div>
                    <div className="text-xs text-zinc-500 tabular-nums">ID: {alloc.creator_id}</div>
                  </td>
                  <td className="py-4 px-4">
                    <span className="badge-gray">{alloc.category}</span>
                  </td>
                  <td className="py-4 px-4 text-zinc-300 tabular-nums">{formatNumber(alloc.follower_count)}</td>
                  <td className="py-4 px-4 text-center">
                    <span className="badge-blue tabular-nums">{alloc.num_posts}</span>
                  </td>
                  <td className="py-4 px-4 font-semibold text-emerald-400 tabular-nums">{formatCurrency(alloc.amount)}</td>
                  <td className="py-4 px-4 text-sm text-zinc-300 tabular-nums">
                    {formatNumber(alloc.expected_low)} -{' '}
                    <span className="text-zinc-100 font-semibold">{formatNumber(alloc.expected_median)}</span> -{' '}
                    {formatNumber(alloc.expected_high)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card">
          <h3 className="text-lg font-semibold text-zinc-100 mb-4">Rejected Creators (Top 10)</h3>
          {(plan.rejected_creators || []).length === 0 ? (
            <p className="text-zinc-500 text-center py-8">No creators rejected</p>
          ) : (
            <div className="space-y-2.5">
              {(plan.rejected_creators || []).map((r, i) => (
                <div key={i} className="p-3 rounded-xl bg-white/[0.025] border border-white/10">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-zinc-100">@{r.username}</span>
                    <span className="badge-red">{r.reason}</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <h3 className="text-lg font-semibold text-zinc-100 mb-4">What Would Change the Plan</h3>
          {(plan.what_would_change || []).length === 0 ? (
            <p className="text-zinc-500 text-center py-8">Plan is stable under current conditions</p>
          ) : (
            <ul className="space-y-3">
              {(plan.what_would_change || []).map((item, i) => (
                <li key={i} className="flex items-start gap-3 text-sm text-zinc-300 p-3 rounded-xl bg-white/[0.02] border border-white/[0.07]">
                  <TrendingUp className="w-5 h-5 text-[#00d9ff] flex-shrink-0 mt-0.5" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div className="card">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold text-zinc-100">Agent Reasoning</h3>
          <button
            onClick={() => setExpandedReasoning(!expandedReasoning)}
            className="no-print text-sm text-[#00d9ff] hover:text-[#7aeaff] flex items-center gap-1 transition-colors"
          >
            {expandedReasoning ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            {expandedReasoning ? 'Collapse' : 'Expand'}
          </button>
        </div>
        <div
          className={`${expandedReasoning ? 'max-h-none' : 'max-h-48'} overflow-hidden whitespace-pre-wrap text-sm text-zinc-300 leading-relaxed font-mono bg-[#0a0a0c]/70 border border-white/[0.08] rounded-xl p-4`}
        >
          {plan.reasoning}
        </div>
      </div>

      <div className="card no-print">
        <h3 className="text-lg font-semibold text-zinc-100 mb-1">Ask the Planner</h3>
        <p className="text-sm text-zinc-400 mb-4">
          Ask follow-up questions like: "Why not @username?", "Cut budget to 600000", "What would change the plan?"
        </p>

        <form onSubmit={handleFollowup} className="flex gap-3 mb-6">
          <input
            type="text"
            value={followupQuestion}
            onChange={(e) => setFollowupQuestion(e.target.value)}
            placeholder="Ask a question about this plan..."
            className="input flex-1"
            disabled={followupLoading}
          />
          <button
            type="submit"
            disabled={followupLoading || !followupQuestion.trim()}
            className="btn-cyan px-5"
          >
            {followupLoading ? <Loader2 className="w-5 h-5 animate-spin" /> : <MessageSquare className="w-5 h-5" />}
          </button>
        </form>

        {followupHistory.length > 0 && (
          <div className="space-y-4">
            {followupHistory.slice().reverse().map((item, i) => (
              <div key={i} className="space-y-2 animate-fade-up">
                <div className="p-3.5 rounded-xl bg-[#00d9ff]/10 border border-[#00d9ff]/25">
                  <p className="font-medium text-[#7aeaff] text-sm">Q: {item.question}</p>
                </div>
                <div className="p-3.5 rounded-xl bg-white/[0.03] border border-white/10">
                  <p className="text-zinc-200 text-sm whitespace-pre-wrap">{item.answer}</p>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {plan.agent_contributions && (
        <div className="card">
          <h3 className="text-lg font-semibold text-zinc-100 mb-4">Agent Contributions</h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            <div className="p-4 rounded-xl bg-[#00d9ff]/[0.06] border border-[#00d9ff]/20">
              <h4 className="font-semibold text-[#7aeaff] mb-2 flex items-center gap-2">
                <TrendingUp className="w-5 h-5" /> Trend Scout
              </h4>
              <p className="text-sm text-zinc-300">
                Top topics: {plan.agent_contributions.trend_scout?.top_topics?.slice(0, 3).map((t: any) => t.topic).join(', ') || 'N/A'}
              </p>
            </div>
            <div className="p-4 rounded-xl bg-emerald-500/[0.07] border border-emerald-500/25">
              <h4 className="font-semibold text-emerald-300 mb-2 flex items-center gap-2">
                <Users className="w-5 h-5" /> Influencer Intel
              </h4>
              <p className="text-sm text-zinc-300">
                Model: {plan.agent_contributions.influencer_intel?.model || 'LightGBM'}
                <br />
                Predictions: {plan.agent_contributions.influencer_intel?.predictions_count || 0} creators
              </p>
            </div>
            <div className="p-4 rounded-xl bg-rose-500/[0.07] border border-rose-500/25">
              <h4 className="font-semibold text-rose-300 mb-2 flex items-center gap-2">
                <AlertCircle className="w-5 h-5" /> Campaign Auditor
              </h4>
              <p className="text-sm text-zinc-300">
                Flagged: {plan.agent_contributions.campaign_auditor?.flagged_count || 0} creators
                <br />
                Types: {plan.agent_contributions.campaign_auditor?.anomaly_types?.join(', ') || 'None'}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
