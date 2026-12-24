import { useState, useEffect } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { ArrowLeft, Sparkles, Loader2, AlertCircle, CheckCircle } from 'lucide-react'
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

const SAMPLE_BRIEFS = [
  {
    name: "Sunscreen Daily Use Launch",
    brand: "SunGuard",
    goal: "reach",
    audience: "Ages 18-30; skincare, beauty, outdoor life",
    topics: "skincare,sunscreen,beauty,outdoor,sunprotection,spf",
    avoid_topics: "medical,violent,adult",
    budget: 1000000,
  },
  {
    name: "Budget Gaming Headset",
    brand: "AudioStrike",
    goal: "repeat_purchase",
    audience: "Students; gaming, technology reviews",
    topics: "gaming,headset,tech,review,esports,streamer",
    avoid_topics: "extreme_dieting",
    budget: 1000000,
  },
  {
    name: "High-Protein Snack",
    brand: "ProteinPunch",
    goal: "awareness",
    audience: "Working adults; fitness, cooking, daily routines",
    topics: "fitness,protein,healthy,cooking,mealprep,snack",
    avoid_topics: "extreme_dieting",
    budget: 1000000,
  },
]

export function BriefForm() {
  const navigate = useNavigate()
  const [searchParams] = useSearchParams()
  const briefId = searchParams.get('brief_id')

  const [formData, setFormData] = useState<BriefFormData>({
    name: '',
    brand: '',
    goal: 'reach',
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
      setSuccess(`Brief "${res.data.name}" created!`)
      navigate(`/brief?brief_id=${res.data.id}`)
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
        plan_date: new Date().toISOString(),
        budget: formData.budget,
      })
      navigate(`/plan/${res.data.plan.id || 'latest'}`)
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Failed to generate plan')
    } finally {
      setGenerating(false)
    }
  }

  const loadSample = (sample: typeof SAMPLE_BRIEFS[0]) => {
    setFormData({
      ...sample,
      topics: sample.topics,
      avoid_topics: sample.avoid_topics,
    })
  }

  return (
    <div className="max-w-3xl mx-auto space-y-8">
      <div className="flex items-center gap-4">
        <button onClick={() => navigate(-1)} className="text-gray-500 hover:text-gray-700">
          <ArrowLeft className="w-5 h-5" />
        </button>
        <div>
          <h2 className="text-3xl font-bold text-gray-900">Campaign Brief</h2>
          <p className="text-gray-600">Define your campaign and generate a spending plan</p>
        </div>
      </div>

      {(error || success) && (
        <div className={`p-4 rounded-lg flex items-center gap-3 ${
          error ? 'bg-red-50 text-red-700 border border-red-200' : 'bg-green-50 text-green-700 border border-green-200'
        }`}>
          {error ? <AlertCircle className="w-5 h-5 flex-shrink-0" /> : <CheckCircle className="w-5 h-5 flex-shrink-0" />}
          <span>{error || success}</span>
        </div>
      )}

      <form onSubmit={handleSubmit} className="card space-y-6">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Campaign Name *</label>
            <input
              name="name"
              value={formData.name}
              onChange={handleChange}
              className="input"
              placeholder="Sunscreen Daily Use Launch"
              required
            />
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">Brand *</label>
            <input
              name="brand"
              value={formData.brand}
              onChange={handleChange}
              className="input"
              placeholder="SunGuard"
              required
            />
          </div>
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Goal *</label>
          <select name="goal" value={formData.goal} onChange={handleChange} className="input" required>
            <option value="reach">Reach first-time buyers</option>
            <option value="awareness">Launch awareness</option>
            <option value="repeat_purchase">Repeat purchase</option>
          </select>
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Target Audience & Topics *</label>
          <textarea
            name="audience"
            value={formData.audience}
            onChange={handleChange}
            className="input"
            rows={3}
            placeholder="Ages 18-30; skincare, beauty, outdoor life"
            required
          />
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Topics to Target (comma-separated) *</label>
          <textarea
            name="topics"
            value={formData.topics}
            onChange={handleChange}
            className="input"
            rows={2}
            placeholder="skincare,sunscreen,beauty,outdoor,sunprotection,spf"
            required
          />
          <p className="text-sm text-gray-500 mt-1">Hashtags/keywords that define relevant creators</p>
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Topics to Avoid (comma-separated)</label>
          <textarea
            name="avoid_topics"
            value={formData.avoid_topics}
            onChange={handleChange}
            className="input"
            rows={2}
            placeholder="medical,violent,adult"
          />
          <p className="text-sm text-gray-500 mt=1">Creators posting these will be excluded</p>
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">Budget (₹) *</label>
          <input
            name="budget"
            type="number"
            value={formData.budget}
            onChange={handleChange}
            className="input"
            min="100000"
            max="10000000"
            step="100000"
            required
          />
          <p className="text-sm text-gray-500 mt-1">Default: ₹10,00,000 (rate card applies per creator tier)</p>
        </div>

        <div className="flex gap-4 pt-4 border-t border-gray-100">
          <button
            type="submit"
            disabled={loading}
            className="btn-primary flex-1 flex items-center justify-center gap-2"
          >
            {loading ? <Loader2 className="w-5 h-5 animate-spin" /> : <Sparkles className="w-5 h-5" />}
            {loading ? 'Saving...' : briefId ? 'Update Brief' : 'Create Brief'}
          </button>

          {briefId && (
            <button
              type="button"
              onClick={handleGeneratePlan}
              disabled={generating}
              className="btn-secondary flex-1 flex items-center justify-center gap-2"
            >
              {generating ? <Loader2 className="w-5 h-5 animate-spin" /> : <Sparkles className="w-5 h-5" />}
              {generating ? 'Generating...' : 'Generate Spending Plan'}
            </button>
          )}
        </div>
      </form>

      <div className="card">
        <h3 className="text-lg font-semibold text-gray-900 mb-4">Quick Start: Sample Briefs</h3>
        <p className="text-sm text-gray-500 mb-4">Click to auto-fill the form with a sample campaign</p>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {SAMPLE_BRIEFS.map((sample, i) => (
            <button
              key={i}
              type="button"
              onClick={() => loadSample(sample)}
              className="p-4 border border-gray-200 rounded-lg hover:border-blue-500 hover:bg-blue-50 transition-colors text-left"
            >
              <p className="font-medium text-gray-900">{sample.name}</p>
              <p className="text-sm text-gray-500 mt-1">{sample.brand} • {sample.goal}</p>
              <p className="text-sm text-gray-400 mt-2">₹{sample.budget.toLocaleString()}</p>
            </button>
          ))}
        </div>
      </div>

      {briefs.length > 0 && (
        <div className="card">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Existing Briefs</h3>
          <div className="space-y-2">
            {briefs.slice(0, 10).map((brief) => (
              <button
                key={brief.id}
                type="button"
                onClick={() => navigate(`/brief?brief_id=${brief.id}`)}
                className="w-full p-4 border border-gray-200 rounded-lg hover:border-blue-500 hover:bg-blue-50 transition-colors text-left"
              >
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
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}