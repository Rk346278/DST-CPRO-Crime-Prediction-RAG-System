import React, { useState, useEffect, useRef, useCallback } from 'react'
import {
  Bot,
  User,
  ArrowUp,
  Sparkles,
  MapPin,
  Clock,
  RotateCcw,
  BookOpen,
  ExternalLink,
  Loader2,
  AlertCircle,
  Shield,
  Hospital,
  Building2,
  Bus,
  Footprints,
  ShieldAlert,
} from 'lucide-react'
import { api, ChatMessage, SafetyChatResponse, SourceMetadata } from '../lib/api'

interface SafetyAssistantViewProps {
  initialLocation?: string
  initialRiskScore?: number
  initialRiskLevel?: string
  crimeType?: string
  dayOfWeek?: string
  hour?: number
  month?: number
  availableAreas?: string[]
  availableCrimeTypes?: string[]
  onSelectArea?: (area: string) => void
  onSelectCrimeType?: (crime: string) => void
  onClose?: () => void
}

interface DisplayMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  timestamp: string
  sources?: SourceMetadata[]
  locationName?: string
  riskLevel?: string
  riskScore?: number
  crimeType?: string
}

function getCrimeSpecificChips(crimeType: string, location: string) {
  const key = crimeType.trim().toUpperCase()
  const baseEmergency = [
    {
      label: 'Police stations',
      icon: <Building2 size={12} className="text-blue-400" />,
      prompt: `Which police stations are closest to ${location} and when should I report ${crimeType} there?`,
    },
    {
      label: 'Compare crime risks',
      icon: <Sparkles size={12} className="text-purple-400" />,
      prompt: `Why did the ML model predict ${crimeType} risk in ${location} and how do other crime types compare right now?`,
    },
  ]

  if (key === 'VEHICLE THEFT') {
    return [
      {
        label: 'Vehicle & parking safety',
        icon: <Shield size={12} className="text-cyan-400" />,
        prompt: `What specific precautions should I take against Vehicle Theft when parking my bike or car in ${location} tonight?`,
      },
      {
        label: 'Transit & safe parking',
        icon: <Bus size={12} className="text-emerald-400" />,
        prompt: `Which metro stations or guarded transit hubs in ${location} are safer for parking or commuting?`,
      },
      {
        label: 'If vehicle is stolen',
        icon: <ShieldAlert size={12} className="text-amber-400" />,
        prompt: `What exact immediate steps should I take if my vehicle is stolen in ${location}?`,
      },
      ...baseEmergency,
    ]
  }

  if (key === 'FRAUD') {
    return [
      {
        label: 'UPI / QR & ATM safety',
        icon: <Shield size={12} className="text-cyan-400" />,
        prompt: `What specific precautions protect against UPI, QR code, and ATM Fraud in ${location}?`,
      },
      {
        label: 'If scammed (1930 steps)',
        icon: <ShieldAlert size={12} className="text-amber-400" />,
        prompt: `What exact steps should I take immediately if I fall victim to digital or financial Fraud in ${location}?`,
      },
      {
        label: 'Transit & commercial hubs',
        icon: <Bus size={12} className="text-emerald-400" />,
        prompt: `Where are the major commercial hubs and transit points in ${location} where payment scams commonly happen?`,
      },
      ...baseEmergency,
    ]
  }

  if (key === 'ROBBERY') {
    return [
      {
        label: 'Anti-robbery precautions',
        icon: <Shield size={12} className="text-cyan-400" />,
        prompt: `What specific precautions should I take against Robbery and snatching in ${location} tonight?`,
      },
      {
        label: 'Travelling alone safely',
        icon: <Footprints size={12} className="text-amber-400" />,
        prompt: `What should I do if I am travelling alone in ${location} to avoid Robbery on side streets or near transit exits?`,
      },
      {
        label: 'Nearby hospitals',
        icon: <Hospital size={12} className="text-emerald-400" />,
        prompt: `Which emergency hospitals and safe 24/7 corridors are nearest to ${location}?`,
      },
      ...baseEmergency,
    ]
  }

  if (key === 'BURGLARY') {
    return [
      {
        label: 'Home & lock security',
        icon: <Shield size={12} className="text-cyan-400" />,
        prompt: `What specific precautions prevent Burglary for apartments, PGs, or shops in ${location}?`,
      },
      {
        label: 'If break-in happens',
        icon: <ShieldAlert size={12} className="text-amber-400" />,
        prompt: `What should I do immediately if I suspect a Burglary or forced entry in ${location}?`,
      },
      {
        label: 'Road & patrol access',
        icon: <Bus size={12} className="text-emerald-400" />,
        prompt: `Which main roads and police stations cover residential sectors in ${location}?`,
      },
      ...baseEmergency,
    ]
  }

  if (key === 'ASSAULT') {
    return [
      {
        label: 'Personal safety & routes',
        icon: <Shield size={12} className="text-cyan-400" />,
        prompt: `What specific precautions help prevent Assault along late-night corridors in ${location}?`,
      },
      {
        label: 'Nearby hospitals',
        icon: <Hospital size={12} className="text-emerald-400" />,
        prompt: `What are the nearest 24/7 hospitals and emergency safe shelters in ${location}?`,
      },
      {
        label: 'Travelling alone',
        icon: <Footprints size={12} className="text-amber-400" />,
        prompt: `How should I plan a solo late-night commute through ${location} given the ${crimeType} risk?`,
      },
      ...baseEmergency,
    ]
  }

  return [
    {
      label: `${crimeType} precautions`,
      icon: <Shield size={12} className="text-cyan-400" />,
      prompt: `What specific precautions should I take against ${crimeType} in ${location} tonight?`,
    },
    {
      label: 'Transit & crowd safety',
      icon: <Bus size={12} className="text-emerald-400" />,
      prompt: `Which metro stations or bus stops in ${location} require extra care for ${crimeType}?`,
    },
    {
      label: 'Nearby hospitals',
      icon: <Hospital size={12} className="text-rose-400" />,
      prompt: `Are there any nearby hospitals or medical centers in ${location}?`,
    },
    ...baseEmergency,
  ]
}

const riskClass: Record<string, string> = {
  LOW: 'badge low',
  MEDIUM: 'badge medium',
  HIGH: 'badge high',
  CRITICAL: 'badge critical',
}

/**
 * Clean, safe Markdown renderer for AI messages.
 */
function MarkdownRenderer({ content }: { content: string }) {
  const lines = content.split('\n')
  const elements: React.ReactNode[] = []
  let currentList: { type: 'ul' | 'ol'; items: string[] } | null = null

  const flushList = (keyPrefix: number) => {
    if (!currentList) return
    if (currentList.type === 'ul') {
      elements.push(
        <ul key={`list-${keyPrefix}`} className="my-2 space-y-1 pl-4 list-disc marker:text-cyan-400">
          {currentList.items.map((it, idx) => (
            <li key={idx} className="text-xs md:text-sm text-[#D1D5DB] leading-relaxed">
              {renderInline(it)}
            </li>
          ))}
        </ul>
      )
    } else {
      elements.push(
        <ol key={`list-${keyPrefix}`} className="my-2 space-y-1 pl-4 list-decimal marker:text-cyan-400 marker:font-semibold">
          {currentList.items.map((it, idx) => (
            <li key={idx} className="text-xs md:text-sm text-[#D1D5DB] leading-relaxed">
              {renderInline(it)}
            </li>
          ))}
        </ol>
      )
    }
    currentList = null
  }

  const renderInline = (text: string): React.ReactNode => {
    const parts: React.ReactNode[] = []
    let remaining = text
    let key = 0

    while (remaining.length > 0) {
      const boldMatch = remaining.match(/\*\*(.*?)\*\*/)
      const codeMatch = remaining.match(/`(.*?)`/)

      const boldIndex = boldMatch ? remaining.indexOf(boldMatch[0]) : -1
      const codeIndex = codeMatch ? remaining.indexOf(codeMatch[0]) : -1

      if (boldIndex === -1 && codeIndex === -1) {
        parts.push(<span key={key++}>{remaining}</span>)
        break
      }

      if (boldIndex !== -1 && (codeIndex === -1 || boldIndex < codeIndex)) {
        if (boldIndex > 0) {
          parts.push(<span key={key++}>{remaining.slice(0, boldIndex)}</span>)
        }
        parts.push(
          <strong key={key++} className="font-bold text-[#F3F4F6]">
            {boldMatch![1]}
          </strong>
        )
        remaining = remaining.slice(boldIndex + boldMatch![0].length)
      } else if (codeIndex !== -1) {
        if (codeIndex > 0) {
          parts.push(<span key={key++}>{remaining.slice(0, codeIndex)}</span>)
        }
        parts.push(
          <code
            key={key++}
            className="px-1.5 py-0.5 rounded bg-[#181A20] text-cyan-300 font-mono text-xs border border-[#292D36]"
          >
            {codeMatch![1]}
          </code>
        )
        remaining = remaining.slice(codeIndex + codeMatch![0].length)
      }
    }

    return parts
  }

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i]
    const trimmed = rawLine.trim()

    if (!trimmed) {
      flushList(i)
      continue
    }

    if (trimmed.startsWith('### ')) {
      flushList(i)
      elements.push(
        <h4 key={i} className="text-sm md:text-base font-bold text-cyan-400 mt-3.5 mb-1.5">
          {trimmed.replace('### ', '')}
        </h4>
      )
      continue
    }

    if (trimmed.startsWith('## ')) {
      flushList(i)
      elements.push(
        <h3 key={i} className="text-base font-bold text-white mt-4 mb-2 pb-1 border-b border-[#292D36]">
          {trimmed.replace('## ', '')}
        </h3>
      )
      continue
    }

    if (trimmed.startsWith('# ')) {
      flushList(i)
      elements.push(
        <h2 key={i} className="text-lg font-bold text-white mt-4 mb-2">
          {trimmed.replace('# ', '')}
        </h2>
      )
      continue
    }

    const bulletMatch = trimmed.match(/^[-*]\s+(.*)$/)
    if (bulletMatch) {
      if (!currentList || currentList.type !== 'ul') {
        flushList(i)
        currentList = { type: 'ul', items: [] }
      }
      currentList.items.push(bulletMatch[1])
      continue
    }

    const numMatch = trimmed.match(/^\d+\.\s+(.*)$/)
    if (numMatch) {
      if (!currentList || currentList.type !== 'ol') {
        flushList(i)
        currentList = { type: 'ol', items: [] }
      }
      currentList.items.push(numMatch[1])
      continue
    }

    flushList(i)
    elements.push(
      <p key={i} className="text-xs md:text-sm text-[#D1D5DB] leading-relaxed mb-2 font-normal">
        {renderInline(trimmed)}
      </p>
    )
  }

  flushList(lines.length)
  return <div className="space-y-0.5">{elements}</div>
}

export const SafetyAssistantView: React.FC<SafetyAssistantViewProps> = ({
  initialLocation = 'Whitefield',
  initialRiskScore,
  initialRiskLevel,
  crimeType = 'Theft',
  dayOfWeek = 'Friday',
  hour = 22,
  month = 8,
  availableAreas = [],
  availableCrimeTypes = [],
  onSelectArea,
  onSelectCrimeType,
}) => {
  const [currentLocation, setCurrentLocation] = useState<string>(initialLocation)
  const [currentCrimeType, setCurrentCrimeType] = useState<string>(crimeType || 'Theft')
  const [currentRiskScore, setCurrentRiskScore] = useState<number | null>(
    initialRiskScore !== undefined ? initialRiskScore : null
  )
  const [currentRiskLevel, setCurrentRiskLevel] = useState<string>(initialRiskLevel || 'HIGH')

  const [messages, setMessages] = useState<DisplayMessage[]>([])
  const [input, setInput] = useState<string>('')
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const messagesEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  // Sync prop updates from dashboard simulation
  useEffect(() => {
    if (initialLocation) {
      setCurrentLocation(initialLocation)
    }
    if (crimeType) {
      setCurrentCrimeType(crimeType)
    }
    if (initialRiskScore !== undefined) {
      setCurrentRiskScore(initialRiskScore)
    }
    if (initialRiskLevel) {
      setCurrentRiskLevel(initialRiskLevel)
    }
  }, [initialLocation, initialRiskScore, initialRiskLevel, crimeType])

  // Auto-scroll to bottom of conversation
  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [])

  useEffect(() => {
    scrollToBottom()
  }, [messages, loading, scrollToBottom])

  // Focus textarea on mount
  useEffect(() => {
    textareaRef.current?.focus()
  }, [])

  // Auto-resize textarea as user types
  const handleInputChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value)
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 120)}px`
    }
  }

  const handleSendMessage = async (textToSend?: string) => {
    const query = (textToSend || input).trim()
    if (!query || loading) return

    const userMsgId = `user_${Date.now()}`
    const newUserMsg: DisplayMessage = {
      id: userMsgId,
      role: 'user',
      content: query,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    }

    const updatedMessages = [...messages, newUserMsg]
    setMessages(updatedMessages)
    setInput('')
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
    }
    setError(null)
    setLoading(true)

    const historyPayload: ChatMessage[] = updatedMessages.slice(0, -1).map((m) => ({
      role: m.role,
      content: m.content,
    }))

    try {
      const response: SafetyChatResponse = await api.chat({
        message: query,
        conversation_history: historyPayload,
        location_name: currentLocation,
        risk_score: currentRiskScore !== null ? currentRiskScore : undefined,
        risk_level: currentRiskScore !== null ? currentRiskLevel : undefined,
        crime_type: currentCrimeType,
        day: dayOfWeek,
        hour: hour,
        month: month,
        city: 'Bangalore',
      })

      if (response.location_name && response.location_name !== currentLocation) {
        setCurrentLocation(response.location_name)
        if (onSelectArea) {
          onSelectArea(response.location_name)
        }
      }
      if (response.crime_type && response.crime_type !== currentCrimeType) {
        setCurrentCrimeType(response.crime_type)
        if (onSelectCrimeType) {
          onSelectCrimeType(response.crime_type)
        }
      }
      if (response.risk_score !== undefined) {
        setCurrentRiskScore(response.risk_score)
      }
      if (response.risk_level) {
        setCurrentRiskLevel(response.risk_level)
      }

      // Filter duplicate sources
      const seenUrls = new Set<string>()
      const uniqueSources: SourceMetadata[] = []
      for (const s of response.sources || []) {
        const key = `${s.source_type}:${s.title}:${s.url || ''}`
        if (!seenUrls.has(key)) {
          seenUrls.add(key)
          uniqueSources.push(s)
        }
      }

      const assistantMsg: DisplayMessage = {
        id: `assistant_${Date.now()}`,
        role: 'assistant',
        content: response.reply,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        sources: uniqueSources,
        locationName: response.location_name,
        riskLevel: response.risk_level,
        riskScore: response.risk_score,
        crimeType: response.crime_type || currentCrimeType,
      }

      setMessages((prev) => [...prev, assistantMsg])
    } catch (err: any) {
      console.error('Chat error:', err)
      setError(err.message || 'Unable to generate response from AI Safety Assistant.')
    } finally {
      setLoading(false)
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSendMessage()
    }
  }

  const handleClearConversation = () => {
    setMessages([])
    setError(null)
    setInput('')
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
    }
    textareaRef.current?.focus()
  }

  const handleAreaChange = (newArea: string) => {
    setCurrentLocation(newArea)
    setCurrentRiskScore(null)
    if (onSelectArea) {
      onSelectArea(newArea)
    }
  }

  const handleCrimeTypeChange = (newCrime: string) => {
    setCurrentCrimeType(newCrime)
    setCurrentRiskScore(null)
    if (onSelectCrimeType) {
      onSelectCrimeType(newCrime)
    }
  }

  const formattedTime = `${String(hour).padStart(2, '0')}:00`
  const suggestionChips = getCrimeSpecificChips(currentCrimeType, currentLocation)

  return (
    <div
      className="chat-panel-container w-full h-[calc(100vh-140px)] min-h-[580px] max-h-[860px]"
      style={{
        backgroundColor: '#11141B',
        borderColor: '#292D36',
      }}
    >
      {/* 1. Compact Header Bar */}
      <header
        className="px-5 py-3.5 border-b flex flex-wrap items-center justify-between gap-3 shrink-0"
        style={{
          backgroundColor: '#11141B',
          borderColor: '#292D36',
        }}
      >
        {/* Brand & Assistant Identity */}
        <div className="flex items-center gap-3">
          <div
            className="w-9 h-9 rounded-xl flex items-center justify-center shrink-0"
            style={{
              backgroundColor: 'rgba(6, 182, 212, 0.12)',
              border: '1px solid rgba(6, 182, 212, 0.3)',
              color: '#06B6D4',
            }}
          >
            <Bot size={20} />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-sm md:text-base font-bold text-[#F3F4F6] m-0 tracking-wide">
                DST-CPRO AI Safety Assistant
              </h2>
              <span
                className="inline-flex items-center gap-1 text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full"
                style={{
                  backgroundColor: 'rgba(6, 182, 212, 0.1)',
                  color: '#38BDF8',
                  border: '1px solid rgba(6, 182, 212, 0.25)',
                }}
              >
                <Sparkles size={10} /> RAG Enabled
              </span>
            </div>
            <p className="text-[11px] text-[#9CA3AF] m-0">
              Tailored to ML-predicted crime type, local emergency infrastructure & tactical playbooks
            </p>
          </div>
        </div>

        {/* Dynamic Context Chips & Controls */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {/* Locality Selector / Badge */}
          {availableAreas.length > 0 ? (
            <div
              className="flex items-center gap-1 px-2.5 py-1 rounded-lg border text-xs"
              style={{
                backgroundColor: '#181A20',
                borderColor: '#292D36',
                color: '#F3F4F6',
              }}
            >
              <MapPin size={12} className="text-cyan-400 shrink-0" />
              <select
                value={currentLocation}
                onChange={(e) => handleAreaChange(e.target.value)}
                className="bg-transparent font-semibold text-xs border-0 outline-none cursor-pointer pr-1"
                style={{
                  color: '#F3F4F6',
                  backgroundColor: '#181A20',
                }}
                title="Select Locality"
              >
                {availableAreas.map((area) => (
                  <option key={area} value={area} style={{ backgroundColor: '#181A20', color: '#F3F4F6' }}>
                    {area}
                  </option>
                ))}
              </select>
            </div>
          ) : (
            <div
              className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs font-semibold"
              style={{
                backgroundColor: '#181A20',
                borderColor: '#292D36',
                color: '#F3F4F6',
              }}
            >
              <MapPin size={12} className="text-cyan-400" />
              <span>{currentLocation}</span>
            </div>
          )}

          {/* Predicted Crime Type Selector / Badge */}
          {availableCrimeTypes.length > 0 ? (
            <div
              className="flex items-center gap-1 px-2.5 py-1 rounded-lg border text-xs"
              style={{
                backgroundColor: '#181A20',
                borderColor: '#292D36',
                color: '#F3F4F6',
              }}
            >
              <ShieldAlert size={12} className="text-amber-400 shrink-0" />
              <select
                value={currentCrimeType}
                onChange={(e) => handleCrimeTypeChange(e.target.value)}
                className="bg-transparent font-semibold text-xs border-0 outline-none cursor-pointer pr-1"
                style={{
                  color: '#F3F4F6',
                  backgroundColor: '#181A20',
                }}
                title="Predicted Crime Type"
              >
                {availableCrimeTypes.map((ct) => (
                  <option key={ct} value={ct} style={{ backgroundColor: '#181A20', color: '#F3F4F6' }}>
                    {ct}
                  </option>
                ))}
              </select>
            </div>
          ) : (
            <div
              className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs font-semibold"
              style={{
                backgroundColor: '#181A20',
                borderColor: '#292D36',
                color: '#F3F4F6',
              }}
            >
              <ShieldAlert size={12} className="text-amber-400" />
              <span>{currentCrimeType}</span>
            </div>
          )}

          {/* Risk Level Badge */}
          <span className={riskClass[currentRiskLevel] || 'badge high'}>
            {currentRiskScore !== null
              ? `${currentRiskLevel} RISK (${currentRiskScore.toFixed(1)}/100)`
              : `ML LIVE RISK · ${currentCrimeType.toUpperCase()}`}
          </span>

          {/* Temporal Window Badge */}
          <div
            className="hidden sm:flex items-center gap-1 px-2 py-1 rounded-lg border text-[11px]"
            style={{
              backgroundColor: '#181A20',
              borderColor: '#292D36',
              color: '#9CA3AF',
            }}
          >
            <Clock size={11} className="text-[#9CA3AF]" />
            <span>
              {dayOfWeek} @ {formattedTime}
            </span>
          </div>

          {/* New Chat Button */}
          <button
            onClick={handleClearConversation}
            className="flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-medium border transition cursor-pointer"
            style={{
              backgroundColor: '#181A20',
              borderColor: '#292D36',
              color: '#D1D5DB',
            }}
            title="Start New Conversation"
          >
            <RotateCcw size={12} />
            <span>New Chat</span>
          </button>
        </div>
      </header>

      {/* 2. Scrollable Conversation Area */}
      <div
        className="flex-1 overflow-y-auto p-4 md:p-6 space-y-4"
        style={{
          backgroundColor: '#0E1118',
        }}
      >
        {/* Compact Welcome Screen (Replaced upon first message) */}
        {messages.length === 0 && (
          <div className="max-w-xl mx-auto py-6 text-center flex flex-col items-center">
            <div
              className="w-11 h-11 rounded-xl flex items-center justify-center mb-3 shadow-md"
              style={{
                backgroundColor: 'rgba(6, 182, 212, 0.12)',
                border: '1px solid rgba(6, 182, 212, 0.3)',
                color: '#06B6D4',
              }}
            >
              <Bot size={22} />
            </div>

            <h3 className="text-lg font-bold text-[#F3F4F6] mb-1.5">
              Crime-Specific Safety Guidance
            </h3>

            <p className="text-xs text-[#9CA3AF] max-w-md mb-6 leading-relaxed">
              Ask about <strong className="text-amber-300">{currentCrimeType}</strong> precautions, risk drivers, emergency steps, or nearby police and hospitals in{' '}
              <strong className="text-[#F3F4F6]">{currentLocation}</strong> ({dayOfWeek} {formattedTime}). You can also ask follow-up doubts anytime.
            </p>

            {/* Small Modern Clickable Chips */}
            <div className="flex flex-wrap justify-center gap-2 w-full">
              {suggestionChips.map((chip, idx) => (
                <button
                  key={idx}
                  onClick={() => handleSendMessage(chip.prompt)}
                  className="chat-chip"
                >
                  {chip.icon}
                  <span>{chip.label}</span>
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Message Stream */}
        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex w-full ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
          >
            {msg.role === 'user' ? (
              /* User Bubble (Right Aligned) */
              <div className="chat-user-msg">
                <div className="flex items-center justify-end gap-1.5 mb-1 text-[11px] font-semibold text-cyan-300">
                  <span>You</span>
                  <User size={12} />
                  <span className="text-[10px] text-[#9CA3AF] font-normal ml-1">{msg.timestamp}</span>
                </div>
                <p className="text-xs md:text-sm leading-relaxed whitespace-pre-wrap m-0 font-normal">
                  {msg.content}
                </p>
              </div>
            ) : (
              /* Assistant Bubble (Left Aligned) */
              <div className="chat-ai-msg">
                <div className="flex items-center justify-between mb-2.5 pb-2 border-b border-[#292D36]">
                  <div className="flex items-center gap-2">
                    <div
                      className="w-5 h-5 rounded-md flex items-center justify-center shrink-0"
                      style={{
                        backgroundColor: 'rgba(6, 182, 212, 0.15)',
                        border: '1px solid rgba(6, 182, 212, 0.3)',
                        color: '#06B6D4',
                      }}
                    >
                      <Bot size={12} />
                    </div>
                    <span className="text-xs font-bold text-[#F3F4F6] tracking-wide">
                      AI Safety Assistant
                    </span>
                    {msg.locationName && (
                      <span className="text-[11px] text-[#9CA3AF]">
                        · <strong className="text-[#E5E7EB]">{msg.locationName}</strong>
                      </span>
                    )}
                    {msg.crimeType && (
                      <span
                        className="text-[10px] font-semibold uppercase tracking-wide px-1.5 py-0.5 rounded"
                        style={{
                          backgroundColor: 'rgba(245, 158, 11, 0.12)',
                          color: '#FCD34D',
                          border: '1px solid rgba(245, 158, 11, 0.28)',
                        }}
                      >
                        {msg.crimeType}
                      </span>
                    )}
                  </div>
                  <span className="text-[10px] text-[#9CA3AF] font-mono">{msg.timestamp}</span>
                </div>

                {/* Markdown Formatted Content */}
                <div className="text-[#E5E7EB]">
                  <MarkdownRenderer content={msg.content} />
                </div>

                {/* Citations & Sources (Directly underneath the response) */}
                {msg.sources && msg.sources.length > 0 && (
                  <div className="mt-3.5 pt-2.5 border-t border-[#292D36]">
                    <span className="text-[10px] font-bold uppercase tracking-wider text-[#9CA3AF] block mb-1.5">
                      Verified Reference Sources
                    </span>
                    <div className="flex flex-wrap gap-2">
                      {msg.sources.map((src, idx) => {
                        const isWiki = src.source_type.toLowerCase() === 'wikipedia'
                        const inner = (
                          <>
                            {isWiki ? (
                              <BookOpen size={11} className="text-cyan-400 shrink-0" />
                            ) : (
                              <MapPin size={11} className="text-emerald-400 shrink-0" />
                            )}
                            <span className="truncate">{src.title}</span>
                            {src.url && (
                              <ExternalLink size={10} className="text-[#9CA3AF] shrink-0 ml-0.5" />
                            )}
                          </>
                        )
                        return src.url ? (
                          <a
                            key={idx}
                            href={src.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs transition truncate max-w-xs"
                            style={{
                              backgroundColor: '#181A20',
                              border: '1px solid #292D36',
                              color: '#D1D5DB',
                            }}
                          >
                            {inner}
                          </a>
                        ) : (
                          <span
                            key={idx}
                            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs truncate max-w-xs"
                            style={{
                              backgroundColor: '#181A20',
                              border: '1px solid #292D36',
                              color: '#D1D5DB',
                            }}
                          >
                            {inner}
                          </span>
                        )
                      })}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        ))}

        {/* Loading / Typing Indicator */}
        {loading && (
          <div className="flex justify-start">
            <div
              className="rounded-2xl rounded-bl-sm p-3.5 border flex items-center gap-2.5"
              style={{
                backgroundColor: '#151922',
                borderColor: '#292D36',
              }}
            >
              <Loader2 size={15} className="text-cyan-400 animate-spin" />
              <span className="text-xs font-medium text-[#D1D5DB]">
                Analyzing {currentCrimeType} risk & retrieving grounded local safety context...
              </span>
            </div>
          </div>
        )}

        {/* Error State */}
        {error && (
          <div
            className="p-3 rounded-xl border text-xs flex items-start gap-2.5"
            style={{
              backgroundColor: 'rgba(127, 29, 29, 0.25)',
              borderColor: 'rgba(239, 68, 68, 0.4)',
              color: '#FCA5A5',
            }}
          >
            <AlertCircle size={15} className="text-red-400 shrink-0 mt-0.5" />
            <div className="flex-1">
              <p className="font-semibold text-red-300 mb-0.5 m-0">Failed to generate response</p>
              <p className="m-0 text-red-200/90">{error}</p>
            </div>
            <button
              onClick={() => handleSendMessage()}
              className="px-2 py-0.5 rounded text-xs font-semibold border transition cursor-pointer"
              style={{
                backgroundColor: 'rgba(185, 28, 28, 0.5)',
                borderColor: 'rgba(239, 68, 68, 0.6)',
                color: '#FFF',
              }}
            >
              Retry
            </button>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* 3. Composer Section (Fixed at bottom of chat panel) */}
      <footer
        className="p-3 md:p-4 border-t shrink-0"
        style={{
          backgroundColor: '#11141B',
          borderColor: '#292D36',
        }}
      >
        {/* Suggestion chips when conversation is active */}
        {messages.length > 0 && !loading && (
          <div className="flex items-center gap-1.5 mb-2.5 overflow-x-auto pb-1 scrollbar-none">
            <span className="text-[10px] uppercase font-bold text-[#9CA3AF] whitespace-nowrap mr-1">
              Further doubts:
            </span>
            {suggestionChips.map((chip, idx) => (
              <button
                key={idx}
                onClick={() => handleSendMessage(chip.prompt)}
                className="chat-chip text-[11px] py-1 px-2.5"
              >
                {chip.icon}
                <span>{chip.label}</span>
              </button>
            ))}
          </div>
        )}

        {/* Chat Composer Box */}
        <div className="chat-composer-box flex items-end gap-2 p-2 relative">
          <textarea
            ref={textareaRef}
            value={input}
            onChange={handleInputChange}
            onKeyDown={handleKeyDown}
            disabled={loading}
            placeholder={`Ask about ${currentCrimeType} precautions or any follow-up doubt in ${currentLocation}...`}
            rows={1}
            className="chat-textarea p-2 leading-relaxed"
            style={{
              backgroundColor: '#181A20',
              color: '#F3F4F6',
              WebkitTextFillColor: '#F3F4F6',
              caretColor: '#FFFFFF',
              opacity: 1,
              fontSize: '14px',
              border: 'none',
              outline: 'none',
              resize: 'none',
              fontFamily: 'inherit',
            }}
          />

          {/* Modern Circular Send Button */}
          <button
            onClick={() => handleSendMessage()}
            disabled={!input.trim() || loading}
            className="chat-send-btn"
            title="Send message (Enter)"
            type="button"
          >
            {loading ? (
              <Loader2 size={16} className="animate-spin text-white" />
            ) : (
              <ArrowUp size={16} className="text-[#0B0D12]" />
            )}
          </button>
        </div>

        {/* Keyboard hint */}
        <div className="flex items-center justify-between text-[11px] text-[#9CA3AF] mt-2 px-1">
          <span>
            Press <strong className="text-[#D1D5DB]">Enter</strong> to send · <strong className="text-[#D1D5DB]">Shift + Enter</strong> for a newline
          </span>
          <span className="hidden sm:inline text-[10px] text-[#6B7280]">
            DST-CPRO AI Safety Assistant
          </span>
        </div>
      </footer>
    </div>
  )
}
