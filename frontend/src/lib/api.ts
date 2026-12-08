const API = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000/api'

export interface SourceMetadata {
  title: string
  source_type: string
  url?: string | null
  retrieval_timestamp: string
}

export interface SafetyAdvisoryResponse {
  location_name: string
  risk_score: number
  risk_level: string
  crime_type?: string
  precautions: string[]
  situational_context: string
  sources: SourceMetadata[]
  retrieval_status: string
}

export interface SafetyAdvisoryRequest {
  location_name: string
  risk_score?: number
  city?: string
  crime_type?: string
  day?: string
  hour?: number
  month?: number
}

export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  timestamp?: string
}

export interface SafetyChatRequest {
  message: string
  conversation_history?: ChatMessage[]
  location_name?: string
  risk_score?: number
  risk_level?: string
  crime_type?: string
  day?: string
  hour?: number
  month?: number
  city?: string
}

export interface SafetyChatResponse {
  reply: string
  location_name: string
  risk_score: number
  risk_level: string
  crime_type?: string
  sources: SourceMetadata[]
  retrieval_status: string
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, init)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(body.detail ?? 'The service is temporarily unavailable.')
  }
  return response.json() as Promise<T>
}

export const api = {
  summary: () => request<any>('/summary'),
  crimeTypes: () => request<{crime_types: string[]}>('/crime-types'),
  hotspots: () => request<{hotspots: any[]}>('/bangalore/hotspots'),
  analytics: () => request<any>('/analytics'),
  performance: () => request<any>('/model-performance'),
  predict: (body: any) => request<any>('/predict', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) }),
  safetyAdvisory: (body: SafetyAdvisoryRequest) =>
    request<SafetyAdvisoryResponse>('/safety-advisory', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  chat: (body: SafetyChatRequest) =>
    request<SafetyChatResponse>('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
}
