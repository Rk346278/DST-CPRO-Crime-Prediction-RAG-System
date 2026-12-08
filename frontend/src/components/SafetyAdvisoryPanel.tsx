import React, { useEffect, useState, useCallback } from 'react'
import {
  Sparkles,
  ShieldAlert,
  ShieldCheck,
  AlertTriangle,
  ExternalLink,
  Loader2,
  RefreshCw,
  MapPin,
  BookOpen,
  Clock,
  Compass,
} from 'lucide-react'
import { api, SafetyAdvisoryResponse, SourceMetadata } from '../lib/api'

interface SafetyAdvisoryPanelProps {
  locationName: string
  riskScore: number
  riskLevel: string
  crimeType: string
  dayOfWeek: string
  hour: number
  month: number
}

const riskBadgeClass: Record<string, string> = {
  LOW: 'badge low',
  MEDIUM: 'badge medium',
  HIGH: 'badge high',
  CRITICAL: 'badge critical',
}

export const SafetyAdvisoryPanel: React.FC<SafetyAdvisoryPanelProps> = ({
  locationName,
  riskScore,
  riskLevel,
  crimeType,
  dayOfWeek,
  hour,
  month,
}) => {
  const [advisory, setAdvisory] = useState<SafetyAdvisoryResponse | null>(null)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)
  const [lastRequestedKey, setLastRequestedKey] = useState<string>('')

  const requestKey = `${locationName}|${riskScore}|${crimeType}|${dayOfWeek}|${hour}|${month}`

  const fetchAdvisory = useCallback(
    async (force: boolean = false) => {
      if (!locationName) return
      if (!force && requestKey === lastRequestedKey && (advisory || loading)) return

      setLoading(true)
      setError(null)
      setLastRequestedKey(requestKey)

      try {
        const data = await api.safetyAdvisory({
          location_name: locationName,
          risk_score: riskScore,
          crime_type: crimeType,
          day: dayOfWeek,
          hour: hour,
          month: month,
          city: 'Bangalore',
        })
        setAdvisory(data)
      } catch (err: any) {
        console.error('Safety advisory retrieval failed:', err)
        setError(err.message || 'Unable to retrieve AI safety advisory for this location.')
      } finally {
        setLoading(false)
      }
    },
    [locationName, riskScore, crimeType, dayOfWeek, hour, month, requestKey, lastRequestedKey, advisory, loading]
  )

  useEffect(() => {
    fetchAdvisory(false)
  }, [locationName, riskScore, crimeType, dayOfWeek, hour, month])

  const timeFormatted = `${String(hour).padStart(2, '0')}:00`

  return (
    <section className="panel p-6 mt-8 border border-neutral-800 bg-neutral-900/80 backdrop-blur-md">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-neutral-800">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-cyan-500/10 border border-cyan-500/30 text-cyan-400">
            <Sparkles size={22} className="animate-pulse" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="eyebrow text-cyan-400 m-0">AI SAFETY ADVISORY</span>
              <span className="text-[10px] uppercase font-bold tracking-wider px-2 py-0.5 rounded bg-neutral-800 text-neutral-400 border border-neutral-700">
                Multi-Source RAG
              </span>
            </div>
            <h2 className="text-xl font-bold text-white m-0 flex items-center gap-2">
              <span>{locationName}</span>
              <small className="text-xs font-normal text-neutral-400">Sector Safety Guidance</small>
            </h2>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <span className={riskBadgeClass[riskLevel] || 'badge medium'}>
            {riskLevel} RISK ({riskScore.toFixed(1)}/100)
          </span>
          <button
            onClick={() => fetchAdvisory(true)}
            disabled={loading}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-neutral-800 hover:bg-neutral-700 text-neutral-200 border border-neutral-700 transition-colors disabled:opacity-50"
            title="Refresh Safety Advisory"
          >
            <RefreshCw size={13} className={loading ? 'animate-spin' : ''} />
            <span>{loading ? 'Analyzing...' : 'Refresh'}</span>
          </button>
        </div>
      </div>

      {/* Context Parameters Bar */}
      <div className="flex flex-wrap items-center gap-3 my-4 text-xs text-neutral-400">
        <span className="flex items-center gap-1 bg-neutral-950/60 px-2.5 py-1 rounded-md border border-neutral-800">
          <Compass size={13} className="text-cyan-400" />
          <span>Crime Category: <strong className="text-neutral-200">{crimeType || 'General'}</strong></span>
        </span>
        <span className="flex items-center gap-1 bg-neutral-950/60 px-2.5 py-1 rounded-md border border-neutral-800">
          <Clock size={13} className="text-cyan-400" />
          <span>Temporal Window: <strong className="text-neutral-200">{dayOfWeek} @ {timeFormatted}</strong></span>
        </span>
        {advisory?.retrieval_status && (
          <span className="flex items-center gap-1 bg-neutral-950/60 px-2.5 py-1 rounded-md border border-neutral-800">
            <span
              className={`w-2 h-2 rounded-full ${
                advisory.retrieval_status === 'SUCCESS' || advisory.retrieval_status === 'CACHED'
                  ? 'bg-emerald-400'
                  : 'bg-amber-400'
              }`}
            />
            <span>Grounding Status: <strong className="text-neutral-200 uppercase">{advisory.retrieval_status}</strong></span>
          </span>
        )}
      </div>

      {/* Loading State */}
      {loading && !advisory && (
        <div className="py-12 flex flex-col items-center justify-center text-center">
          <Loader2 size={36} className="text-cyan-400 animate-spin mb-3" />
          <p className="text-neutral-200 font-semibold text-sm">Synthesizing Real-World Context...</p>
          <p className="text-neutral-500 text-xs mt-1 max-w-md">
            Querying OpenStreetMap infrastructure, retrieving Wikipedia locality background, and generating grounded civilian precautions via Gemini.
          </p>
        </div>
      )}

      {/* Error State */}
      {error && (
        <div className="p-4 rounded-xl bg-red-950/30 border border-red-500/40 text-red-200 my-4 flex items-start gap-3">
          <AlertTriangle size={20} className="text-red-400 shrink-0 mt-0.5" />
          <div className="flex-1 text-xs">
            <p className="font-semibold text-sm text-red-300 mb-1">Safety Advisory Generation Error</p>
            <p>{error}</p>
            <button
              onClick={() => fetchAdvisory(true)}
              className="mt-2.5 px-3 py-1 rounded bg-red-900/60 hover:bg-red-800/80 text-red-100 text-xs font-semibold border border-red-700/60 transition"
            >
              Retry Advisory Request
            </button>
          </div>
        </div>
      )}

      {/* Advisory Content Display */}
      {advisory && (
        <div className="space-y-6 mt-4">
          {/* Situational Context */}
          <div className="p-4 rounded-xl bg-neutral-950/70 border border-neutral-800">
            <span className="text-[11px] font-extrabold tracking-wider text-cyan-400 uppercase block mb-1.5">
              Situational Context & Physical Layout
            </span>
            <p className="text-sm text-neutral-200 leading-relaxed m-0">
              {advisory.situational_context}
            </p>
          </div>

          {/* Actionable Precautions */}
          <div>
            <div className="flex items-center gap-2 mb-3">
              <ShieldCheck size={18} className="text-cyan-400" />
              <h3 className="text-sm font-bold text-white tracking-wide uppercase m-0">
                Actionable Civilian Precautions
              </h3>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {advisory.precautions.map((precaution: string, idx: number) => (
                <div
                  key={idx}
                  className="flex items-start gap-3 p-3.5 rounded-xl bg-neutral-950/40 border border-neutral-800/80 hover:border-cyan-500/40 transition-colors"
                >
                  <span className="flex items-center justify-center w-6 h-6 rounded-full bg-cyan-500/10 text-cyan-400 font-bold text-xs shrink-0 border border-cyan-500/30 mt-0.5">
                    {idx + 1}
                  </span>
                  <p className="text-xs text-neutral-300 leading-relaxed m-0 font-normal">
                    {precaution}
                  </p>
                </div>
              ))}
            </div>
          </div>

          {/* Clickable Verified Sources */}
          {advisory.sources && advisory.sources.length > 0 && (
            <div className="pt-4 border-t border-neutral-800">
              <span className="text-[10px] font-bold tracking-wider text-neutral-400 uppercase block mb-2">
                Verified Ground Truth Sources
              </span>
              <div className="flex flex-wrap gap-2.5">
                {advisory.sources.map((src: SourceMetadata, idx: number) => {
                  const isWiki = src.source_type.toLowerCase() === 'wikipedia'
                  return (
                    <a
                      key={idx}
                      href={src.url || '#'}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="group flex items-center gap-2 px-3 py-1.5 rounded-lg bg-neutral-950 border border-neutral-800 hover:border-cyan-500/50 hover:bg-neutral-800/60 transition-all text-xs text-neutral-300"
                    >
                      {isWiki ? (
                        <BookOpen size={14} className="text-cyan-400 shrink-0" />
                      ) : (
                        <MapPin size={14} className="text-emerald-400 shrink-0" />
                      )}
                      <span className="font-medium group-hover:text-cyan-300 transition-colors">
                        {src.title}
                      </span>
                      <span className="text-[10px] uppercase font-bold text-neutral-500 px-1.5 py-0.5 rounded bg-neutral-900 border border-neutral-800">
                        {src.source_type}
                      </span>
                      {src.url && (
                        <ExternalLink size={12} className="text-neutral-500 group-hover:text-cyan-400 transition-colors ml-0.5" />
                      )}
                    </a>
                  )
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
