import { useEffect, useState } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { ArrowLeft, Users, TrendingUp, AlertCircle, ChevronDown, ChevronUp, MessageSquare, Loader2, Download, RefreshCw } from 'lucide-react'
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
    return (
      <div className="flex items-center justify-center h-64">
        <div className="animate-spin rounded-full h-12 w-12 border-4 border-blue-600 border-t-transparent"></div>
      </div>
    )
  }

  if (error || !plan) {
    return (
      <div className="text-center py-16">
        <AlertCircle className="w-16 h-16 text-red-500 mx-auto mb-4" />
        <h2 className="text-xl font-semibold text-gray-900">Unable to Load Plan</h2>
        <p className="text-gray-500 mt-2">{error || 'Plan not found'}</p>
        <button onClick={() => navigate('/')} className="btn-primary mt-4">Back to Dashboard</button>
      </div>
    )
  }

  const formatCurrency = (n: number) => `₹${n.toLocaleString()}`
  const formatNumber = (n: number) => n.toLocaleString()

  const totalExpectedViews = plan.allocations.reduce((sum, a) => sum + a.expected_median, 0)

  return (
    <div className="space-y-8">
      <div className="flex items-center gap-4">
        <button onClick={() => navigate(-1)} className="text-gray-500 hover:text-gray-700">
          <ArrowLeft className="w-5 h-5" />
        </button>
        <div>
          <h2 className="text-3xl font-bold text-gray-900">Spending Plan #{plan.id}</h2>
          <p className="text-gray-600">
            Generated {new Date(plan.plan_date).toLocaleDateString()} • Status: {plan.status}
            {typeof plan.latency_ms === 'number' ? ` • ${Math.round(plan.latency_ms)} ms` : ''}
            {typeof plan.llm_cost_usd === 'number' ? ` • Cost: $${plan.llm_cost_usd.toFixed(4)} (${plan.llm_model || 'fallback'})` : ''}
          </p>
        </div>
        <div className="ml-auto flex gap-3">
          {plan.status !== 'approved' && (
            <button onClick={handleApprove} className="btn-primary flex items-center gap-2">
              Approve Plan
            </button>
          )}
          <button onClick={handleRegenerate} disabled={loading} className="btn-secondary flex items-center gap-2">
            <RefreshCw className="w-4 h-4" />
            Regenerate
          </button>
          <button onClick={() => window.print()} className="btn-secondary flex items-center gap-2">
            <Download className="w-4 h-4" />
            Print / PDF
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
        <div className="card">
          <p className="text-sm text-gray-500">Total Budget</p>
          <p className="text-3xl font-bold text-gray-900 mt-1">{formatCurrency(plan.total_budget)}</p>
        </div>
        <div className="card">
          <p className="text-sm text-gray-500">Allocated</p>
          <p className="text-3xl font-bold text-green-600 mt-1">{formatCurrency(plan.allocated_budget)}</p>
        </div>
        <div className="card">
          <p className="text-sm text-gray-500">Creators Selected</p>
          <p className="text-3xl font-bold text-gray-900 mt-1">{plan.allocations.length}</p>
        </div>
        <div className="card">
          <p className="text-sm text-gray-500">Expected Views</p>
          <p className="text-3xl font-bold text-blue-600 mt-1">{formatNumber(totalExpectedViews)}</p>
        </div>
      </div>

      <div className="card">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold text-gray-900">Allocated Creators</h3>
          <span className="badge badge-blue">{plan.allocations.length} creators</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr className="border-b border-gray-200 text-left text-sm text-gray-500">
                <th className="pb-3 px-4">Rank</th>
                <th className="pb-3 px-4">Creator</th>
                <th className="pb-3 px-4">Category</th>
                <th className="pb-3 px-4">Followers</th>
                <th className="pb-3 px-4">Posts</th>
                <th className="pb-3 px-4">Amount</th>
                <th className="pb-3 px-4">Expected Views (Low-Med-High)</th>
              </tr>
            </thead>
            <tbody>
              {plan.allocations.map((alloc) => (
                <tr key={alloc.creator_id} className="border-b border-gray-100 hover:bg-gray-50">
                  <td className="py-4 px-4 font-semibold text-gray-900">#{alloc.rank}</td>
                  <td className="py-4 px-4">
                    <div className="font-medium text-gray-900">@{alloc.username}</div>
                    <div className="text-xs text-gray-500">ID: {alloc.creator_id}</div>
                  </td>
                  <td className="py-4 px-4">
                    <span className="badge badge-gray">{alloc.category}</span>
                  </td>
                  <td className="py-4 px-4 text-gray-600">{formatNumber(alloc.follower_count)}</td>
                  <td className="py-4 px-4 text-center">
                    <span className="badge badge-blue">{alloc.num_posts}</span>
                  </td>
                  <td className="py-4 px-4 font-medium text-gray-900">{formatCurrency(alloc.amount)}</td>
                  <td className="py-4 px-4 text-sm text-gray-600">
                    {formatNumber(alloc.expected_low)} - {formatNumber(alloc.expected_median)} - {formatNumber(alloc.expected_high)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Rejected Creators (Top 10)</h3>
          {(plan.rejected_creators || []).length === 0 ? (
            <p className="text-gray-500 text-center py-8">No creators rejected</p>
          ) : (
            <div className="space-y-2">
              {(plan.rejected_creators || []).map((r, i) => (
                <div key={i} className="p-3 border border-gray-200 rounded-lg">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-gray-900">@{r.username}</span>
                    <span className="badge badge-red">{r.reason}</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">What Would Change the Plan</h3>
          {(plan.what_would_change || []).length === 0 ? (
            <p className="text-gray-500 text-center py-8">Plan is stable under current conditions</p>
          ) : (
            <ul className="space-y-2">
              {(plan.what_would_change || []).map((item, i) => (
                <li key={i} className="flex items-start gap-3 text-sm text-gray-700">
                  <TrendingUp className="w-5 h-5 text-orange-500 flex-shrink-0 mt-0.5" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div className="card">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold text-gray-900">Agent Reasoning</h3>
          <button
            onClick={() => setExpandedReasoning(!expandedReasoning)}
            className="text-sm text-blue-600 hover:text-blue-700 flex items-center gap-1"
          >
            {expandedReasoning ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            {expandedReasoning ? 'Collapse' : 'Expand'}
          </button>
        </div>
        <div className={`${expandedReasoning ? 'max-h-none' : 'max-h-48'} overflow-hidden transition-max-h duration-300 whitespace-pre-wrap text-sm text-gray-700 leading-relaxed`}>
          {plan.reasoning}
        </div>
      </div>

      <div className="card">
        <h3 className="text-lg font-semibold text-gray-900 mb-4">Ask the Planner</h3>
        <p className="text-sm text-gray-500 mb-4">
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
            className="btn-primary"
          >
            {followupLoading ? <Loader2 className="w-5 h-5 animate-spin" /> : <MessageSquare className="w-5 h-5" />}
          </button>
        </form>

        {followupHistory.length > 0 && (
          <div className="space-y-4">
            {followupHistory.slice().reverse().map((item, i) => (
              <div key={i} className="space-y-2">
                <div className="p-3 bg-blue-50 rounded-lg">
                  <p className="font-medium text-blue-900">Q: {item.question}</p>
                </div>
                <div className="p-3 bg-gray-50 rounded-lg">
                  <p className="text-gray-700">{item.answer}</p>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {plan.agent_contributions && (
        <div className="card">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Agent Contributions</h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="p-4 bg-blue-50 rounded-lg">
              <h4 className="font-medium text-blue-900 mb-2 flex items-center gap-2">
                <TrendingUp className="w-5 h-5" /> Trend Scout
              </h4>
              <p className="text-sm text-blue-700">
                Top topics: {plan.agent_contributions.trend_scout?.top_topics?.slice(0, 3).map((t: any) => t.topic).join(', ') || 'N/A'}
              </p>
            </div>
            <div className="p-4 bg-green-50 rounded-lg">
              <h4 className="font-medium text-green-900 mb-2 flex items-center gap-2">
                <Users className="w-5 h-5" /> Influencer Intel
              </h4>
              <p className="text-sm text-green-700">
                Model: {plan.agent_contributions.influencer_intel?.model || 'LightGBM'}
                <br />
                Predictions: {plan.agent_contributions.influencer_intel?.predictions_count || 0} creators
              </p>
            </div>
            <div className="p-4 bg-red-50 rounded-lg">
              <h4 className="font-medium text-red-900 mb-2 flex items-center gap-2">
                <AlertCircle className="w-5 h-5" /> Campaign Auditor
              </h4>
              <p className="text-sm text-red-700">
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