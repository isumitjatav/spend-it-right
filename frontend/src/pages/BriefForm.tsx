import { useState, useEffect } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { ArrowLeft, Sparkles, Loader2, AlertCircle, CheckCircle, Wand2, Calendar } from 'lucide-react'
import axios from 'axios'

interface BriefFormData {
  name: string
  brand: string
  goal: string
  audience: string
  topics: string
  avoid_topics: string
  budget: number
}

interface Brief {
  id: number
  name: string
  brand: string
  goal: string
  audience: string
  topics: string[]
  avoid_topics: string[]
  budget: number
  created_at: string
}

const APPENDIX_PLAN_DATES = [
  { value: '2019-08-29T00:00:00', label: '2019-08-29 (Week 1 — full 4w horizon)' },
  { value: '2019-09-05T00:00:00', label: '2019-09-05 (Week 2 — full 4w horizon)' },
  { value: '2019-09-12T00:00:00', label: '2019-09-12 (Week 3 — default demo date)' },
  { value: '2019-09-19T00:00:00', label: '2019-09-19 (Week 4)' },
  { value: '2019-09-26T00:00:00', label: '2019-09-26 (Week 5)' },
]

const SAMPLE_BRIEFS = [
  {
    name: 'Budget Gaming Headset',
    brand: 'AudioStrike',
    goal: 'launch awareness',
    audience: 'Students; gaming, gameplay, technology reviews',
    topics: 'gaming,gameplay,review,tech,walkthrough,lets play',
    avoid_topics: 'violent,adult,nsfw',
    budget: 1000000,
  },
  {
    name: 'Daily Tech & Productivity App',
    brand: 'FlowDesk',
    goal: 'reach',
    audience: 'Young professionals; tech, tutorials, reviews, entertainment',
    topics: 'entertainment,tutorial,review,vlog,science & technology',
    avoid_topics: 'medical,extreme_dieting',
    budget: 1000000,
  },
  {
    name: 'Lifestyle & Everyday Creator Push',
    brand: 'DailyGood',
    goal: 'repeat purchase',
    audience: 'Ages 18-30; music, comedy, vlogs, everyday lifestyle',
    topics: 'people & blogs,vlog,music,comedy,lifestyle,entertainment',
    avoid_topics: 'violent,adult',
    budget: 1000000,
  },
]

function GeneratingSkeleton() {
  return (
    <div className="card border-[#00d9ff]/30 shadow-[0_0_28px_-10px_rgba(0,217,255,0.45)] space-y-4 animate-fade-up">
      <div className="flex items-center gap-3">
        <span className="h-2.5 w-2.5 rounded-full bg-[#00d9ff] animate-pulse shadow-[0_0_12px_rgba(0,217,255,0.9)]" />
        <p className="text-sm font-medium text-[#7aeaff]">
          Running Trend Scout, Influencer Intel &amp; Campaign Auditor…
        </p>
      </div>
      <div className="grid grid-cols-3 gap-3">
        <div className="skeleton h-14" />
        <div className="skeleton h-14" />
        <div className="skeleton h-14" />
      </div>
      <div className="space-y-2">
        <div className="skeleton h-3.5 w-5/6" />
        <div className="skeleton h-3.5 w-2/3" />
      </div>
    </div>
  )
}

export function BriefForm() {
  const navigate = useNavigate()
  const [searchParams] = useSearchParams()
  const briefId = searchParams.get('brief_id')

  const [plainText, setPlainText] = useState('')
  const [parsing, setParsing] = useState(false)
  const [planDate, setPlanDate] = useState('2019-09-12T00:00:00')
  const [formData, setFormData] = useState<BriefFormData>({
    name: '',
    brand: '',
    goal: 'launch awareness',
    audience: '',
    topics: '',
    avoid_topics: '',
    budget: 1000000,
  })
  const [briefs, setBriefs] = useState<Brief[]>([])
  const [loading, setLoading] = useState(false)
  const [generating, setGenerating] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [success, setSuccess] = useState<string | null>(null)

  useEffect(() => {
    fetchBriefs()
    if (briefId) {
      loadBrief(parseInt(briefId))
    }
  }, [briefId])

  const fetchBriefs = async () => {
    try {
      const res = await axios.get('/api/briefs')
      setBriefs(res.data)
    } catch (err) {
      console.error('Failed to fetch briefs:', err)
    }
  }

  const loadBrief = async (id: number) => {
    try {
      const res = await axios.get(`/api/briefs/${id}`)
      const brief = res.data
      setFormData({
        name: brief.name,
        brand: brief.brand,
        goal: brief.goal,
        audience: brief.audience,
        topics: Array.isArray(brief.topics) ? brief.topics.join(',') : brief.topics,
        avoid_topics: Array.isArray(brief.avoid_topics) ? brief.avoid_topics.join(',') : brief.avoid_topics,
        budget: brief.budget,
      })
    } catch (err) {
      console.error('Failed to load brief:', err)
    }
  }

  const handleParsePlainBrief = async () => {
    if (!plainText.trim()) return
    setParsing(true)
    setError(null)
    setSuccess(null)
    try {
      const res = await axios.post('/api/briefs/parse', { text: plainText })
      const p = res.data
      setFormData({
        name: p.name || formData.name,
        brand: p.brand || formData.brand,
        goal: p.goal || 'reach',
        audience: p.audience || plainText.slice(0, 180),
        topics: Array.isArray(p.topics) ? p.topics.join(',') : '',
        avoid_topics: Array.isArray(p.avoid_topics) ? p.avoid_topics.join(',') : '',
        budget: Number(p.budget) || 1000000,
      })
      const meta = p._llm_meta
      setSuccess(
        `Parsed brief via ${meta?.model || 'parser'} ($${Number(meta?.cost_usd || 0).toFixed(4)}). Review fields below and save!`
      )
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to parse plain-language brief')
    } finally {
      setParsing(false)
    }
  }

  const handleChange = (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement>) => {
    const { name, value } = e.target
    setFormData(prev => ({
      ...prev,
      [name]: name === 'budget' ? parseInt(value) || 0 : value,
    }))
    setError(null)
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    setSuccess(null)
    try {
      const payload = {
        ...formData,
        topics: formData.topics.split(',').map(t => t.trim()).filter(Boolean),
        avoid_topics: formData.avoid_topics.split(',').map(t => t.trim()).filter(Boolean),
      }
      const res = await axios.post('/api/briefs', payload)
      setSuccess(`Brief "${res.data.name}" saved! Click "Generate Spending Plan" to run all 3 agents.`)
      navigate(`/brief?brief_id=${res.data.id}`)
      fetchBriefs()
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to create brief')
    } finally {
      setLoading(false)
    }
  }

  const handleGeneratePlan = async () => {
    if (!briefId) {
      setError('Please save the brief first')
      return
    }
    setGenerating(true)
    setError(null)
    try {
      const res = await axios.post('/api/plans/generate', {
        brief_id: parseInt(briefId),
        plan_date: planDate,
        budget: formData.budget,
      })
      navigate(`/plan/${res.data.plan.id || 'latest'}`)
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to generate plan')
    } finally {
      setGenerating(false)
    }
  }

  return (
    <div className="max-w-3xl mx-auto space-y-8">
      <div className="flex items-center gap-4 animate-fade-up">
        <button
          onClick={() => navigate(-1)}
          className="p-2 rounded-xl bg-white/[0.04] border border-white/10 text-zinc-400 hover:text-zinc-100 hover:border-white/20 transition-colors"
        >
          <ArrowLeft className="w-5 h-5" />
        </button>
        <div>
          <h2 className="text-3xl font-bold tracking-tight text-zinc-100">Campaign Brief</h2>
          <p className="text-zinc-400 mt-0.5">Write in plain language or fill structured fields to generate a grounded spending plan</p>
        </div>
      </div>

      {/* Plain-Language AI Brief Parser */}
      <div className="card border-[#00d9ff]/25 space-y-3 animate-fade-up" style={{ animationDelay: '40ms' }}>
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Wand2 className="w-5 h-5 text-[#00d9ff]" />
            <h3 className="text-base font-semibold text-zinc-100">Quick Parse: Describe Your Brief in Plain Language</h3>
          </div>
          <span className="badge-blue">AI Brief Reader</span>
        </div>
        <textarea
          value={plainText}
          onChange={(e) => setPlainText(e.target.value)}
          className="input"
          rows={3}
          placeholder='e.g. "Launch awareness for NovaSound gaming headset with ₹8 lakh budget targeting gaming and tech review creators. Avoid violent or adult content."'
        />
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-xs text-zinc-500">
            Converts plain English into structured topics, avoid rules, goal, and INR budget (zero hallucinated numbers).
          </p>
          <button
            type="button"
            onClick={handleParsePlainBrief}
            disabled={parsing || !plainText.trim()}
            className="btn-cyan gap-2"
          >
            {parsing ? <Loader2 className="w-4 h-4 animate-spin" /> : <Wand2 className="w-4 h-4" />}
            {parsing ? 'Parsing…' : 'Parse Brief'}
          </button>
        </div>
      </div>

      {(error || success) && (
        <div className={`p-4 rounded-xl flex items-center gap-3 backdrop-blur-md border animate-fade-up ${
          error
            ? 'bg-rose-500/10 text-rose-200 border-rose-500/30'
            : 'bg-emerald-500/10 text-emerald-200 border-emerald-500/30'
        }`}>
          {error ? <AlertCircle className="w-5 h-5 flex-shrink-0 text-rose-400" /> : <CheckCircle className="w-5 h-5 flex-shrink-0 text-emerald-400" />}
          <span className="text-sm">{error || success}</span>
        </div>
      )}

      {generating && <GeneratingSkeleton />}

      <form onSubmit={handleSubmit} className="card space-y-6 animate-fade-up" style={{ animationDelay: '80ms' }}>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div>
            <label className="block text-sm font-medium text-zinc-300 mb-1.5">Campaign Name *</label>
            <input name="name" value={formData.name} onChange={handleChange} className="input" placeholder="Budget Gaming Headset" required />
          </div>
          <div>
            <label className="block text-sm font-medium text-zinc-300 mb-1.5">Brand *</label>
            <input name="brand" value={formData.brand} onChange={handleChange} className="input" placeholder="AudioStrike" required />
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div>
            <label className="block text-sm font-medium text-zinc-300 mb-1.5">Goal *</label>
            <select name="goal" value={formData.goal} onChange={handleChange} className="input" required>
              <option value="launch awareness" className="bg-[#0a0a0c]">Launch awareness</option>
              <option value="reach" className="bg-[#0a0a0c]">Reach first-time buyers</option>
              <option value="repeat purchase" className="bg-[#0a0a0c]">Repeat purchase</option>
            </select>
          </div>
          <div>
            <label className="block text-sm font-medium text-zinc-300 mb-1.5 flex items-center gap-1.5">
              <Calendar className="w-4 h-4 text-[#00d9ff]" /> Plan Date (Test Window)
            </label>
            <select value={planDate} onChange={(e) => setPlanDate(e.target.value)} className="input">
              {APPENDIX_PLAN_DATES.map((d) => (
                <option key={d.value} value={d.value} className="bg-[#0a0a0c]">{d.label}</option>
              ))}
            </select>
          </div>
        </div>

        <div>
          <label className="block text-sm font-medium text-zinc-300 mb-1.5">Target Audience &amp; Context *</label>
          <textarea name="audience" value={formData.audience} onChange={handleChange} className="input" rows={2} placeholder="Students; gaming, gameplay, technology reviews" required />
        </div>

        <div>
          <label className="block text-sm font-medium text-zinc-300 mb-1.5">Topics to Target (comma-separated) *</label>
          <textarea name="topics" value={formData.topics} onChange={handleChange} className="input" rows={2} placeholder="gaming,gameplay,review,tech,walkthrough" required />
        </div>

        <div>
          <label className="block text-sm font-medium text-zinc-300 mb-1.5">Topics to Avoid (comma-separated)</label>
          <textarea name="avoid_topics" value={formData.avoid_topics} onChange={handleChange} className="input" rows={2} placeholder="violent,adult,nsfw" />
        </div>

        <div>
          <label className="block text-sm font-medium text-zinc-300 mb-1.5">Budget (₹) *</label>
          <input name="budget" type="number" value={formData.budget} onChange={handleChange} className="input tabular-nums" min="50000" max="10000000" step="50000" required />
          <p className="text-xs text-zinc-500 mt-1.5">Default: ₹10,00,000 · Rate card &amp; limits (≥4 creators, ≤2 mega, ≤3 posts, ≤35%/creator) enforced automatically</p>
        </div>

        <div className="flex flex-col sm:flex-row gap-3 pt-4 border-t border-white/10">
          <button type="submit" disabled={loading} className="btn-cyan flex-1 gap-2 py-2.5">
            {loading ? <Loader2 className="w-5 h-5 animate-spin" /> : <Sparkles className="w-5 h-5" />}
            {loading ? 'Saving...' : briefId ? 'Save as New Brief' : 'Save Brief'}
          </button>

          {briefId && (
            <button type="button" onClick={handleGeneratePlan} disabled={generating} className="btn-primary flex-1 gap-2 py-2.5">
              {generating ? <Loader2 className="w-5 h-5 animate-spin" /> : <Sparkles className="w-5 h-5" />}
              {generating ? 'Generating...' : 'Generate Spending Plan'}
            </button>
          )}
        </div>
      </form>

      <div className="card animate-fade-up" style={{ animationDelay: '160ms' }}>
        <h3 className="text-lg font-semibold text-zinc-100 mb-1">Sample Briefs (YouNiverse Matched)</h3>
        <p className="text-sm text-zinc-400 mb-4">Click to auto-fill a brief matching the real YouNiverse creator catalog</p>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {SAMPLE_BRIEFS.map((sample, i) => (
            <button key={i} type="button" onClick={() => setFormData({ ...sample })} className="p-4 rounded-xl glass-hover text-left">
              <p className="font-medium text-zinc-100">{sample.name}</p>
              <p className="text-xs text-zinc-400 mt-1">{sample.brand} • {sample.goal}</p>
              <p className="text-sm font-semibold text-[#00d9ff] mt-2.5 tabular-nums">₹{sample.budget.toLocaleString()}</p>
            </button>
          ))}
        </div>
      </div>

      {briefs.length > 0 && (
        <div className="card animate-fade-up" style={{ animationDelay: '220ms' }}>
          <h3 className="text-lg font-semibold text-zinc-100 mb-4">Saved Briefs</h3>
          <div className="space-y-2.5">
            {briefs.slice(0, 10).map((brief) => (
              <button key={brief.id} type="button" onClick={() => navigate(`/brief?brief_id=${brief.id}`)} className="w-full p-4 rounded-xl glass-hover text-left">
                <div className="flex items-center justify-between gap-3">
                  <div>
                    <p className="font-medium text-zinc-100">{brief.name}</p>
                    <p className="text-sm text-zinc-400 mt-0.5">{brief.brand} • {brief.goal}</p>
                  </div>
                  <div className="text-right shrink-0">
                    <p className="font-semibold text-emerald-400 tabular-nums">₹{brief.budget.toLocaleString()}</p>
                    <p className="text-xs text-zinc-500 mt-0.5">{new Date(brief.created_at).toLocaleDateString()}</p>
                  </div>
                </div>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
