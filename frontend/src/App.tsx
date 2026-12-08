import { useEffect, useState } from 'react'
import { Activity, Map, ShieldAlert, Navigation, Settings, BarChart2, Bot, MessageSquare, Sparkles } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from './lib/api'
import { RiskMap } from './components/RiskMap'
import { SafetyAssistantView } from './components/SafetyAssistantView'

const DAYS = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
const MONTHS = ['January','February','March','April','May','June','July','August','September','October','November','December']
const riskClass: Record<string,string> = { LOW:'low', MEDIUM:'medium', HIGH:'high', CRITICAL:'critical' }

function App() {
  const [page, setPage] = useState<'risk'|'assistant'|'routes'|'performance'>('risk')
  const [types, setTypes] = useState<string[]>([])
  const [analytics, setAnalytics] = useState<any>(null)
  const [performance, setPerformance] = useState<any>(null)
  const [summary, setSummary] = useState<any>(null)
  const [result, setResult] = useState<any>(null)
  const [routes, setRoutes] = useState<any>(null)
  const [focus, setFocus] = useState<any>(null)
  const [loading, setLoading] = useState(false)
  const [loadingRoutes, setLoadingRoutes] = useState(false)
  const [error, setError] = useState('')
  const [form, setForm] = useState({ day_of_week:'Saturday', hour:23, month:8, crime_type:'' })

  useEffect(() => { 
    Promise.all([api.crimeTypes(), api.analytics(), api.performance(), api.summary()]).then(([c,a,p,s]) => { 
      setTypes(c.crime_types); 
      setAnalytics(a); 
      setPerformance(p); 
      setSummary(s);
      setForm(x => ({...x, crime_type: x.crime_type || c.crime_types[0]})) 
    }).catch(e => setError(e.message)) 
  }, [])

  const timeText = `${String(form.hour).padStart(2,'0')}:00`

  const analyze = async () => { 
    setLoading(true); 
    setError(''); 
    try { 
      const data = await api.predict(form); 
      setResult(data); 
      setFocus(data.top_risky_areas[0] ?? null);
      
      if (page === 'routes') {
        loadRoutes(form);
      }
    } catch (e:any) { 
      setError(e.message) 
    } finally { 
      setLoading(false) 
    } 
  }

  const loadRoutes = async (formData = form) => {
    setLoadingRoutes(true);
    try {
      const routeData = await fetch('http://localhost:8000/api/patrol-routes', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(formData)
      }).then(r => r.json());
      setRoutes(routeData);
    } catch (e:any) {
      console.error(e);
    } finally {
      setLoadingRoutes(false);
    }
  }

  const nav = (target:'risk'|'assistant'|'routes'|'performance') => { 
    setPage(target); 
    if (target === 'routes' && result && !routes) {
      loadRoutes();
    }
    window.scrollTo({top:0,behavior:'smooth'}) 
  }

  const activeArea = focus ?? result?.top_risky_areas?.[0] ?? null

  return <div className="app">
    <div className="app-container">
      <aside>
        <button className="brand" onClick={() => nav('risk')}>
          <div className="flex items-center gap-2">
            <ShieldAlert size={28} className="text-brand-500" />
            <span>DST-CPRO</span>
          </div>
          <small>INTELLIGENCE DASHBOARD</small>
        </button>
        
        <div className="navlinks mt-4">
          <button className={page === 'risk' ? 'active' : ''} onClick={() => nav('risk')}>
            <Map size={18} /> Hotspots Analysis
          </button>
          <button className={page === 'assistant' ? 'active' : ''} onClick={() => nav('assistant')}>
            <Bot size={18} className="text-cyan-400" /> AI Safety Assistant
          </button>
          <button className={page === 'routes' ? 'active' : ''} onClick={() => nav('routes')}>
            <Navigation size={18} /> Patrol Routes
          </button>
          <button className={page === 'performance' ? 'active' : ''} onClick={() => nav('performance')}>
            <Activity size={18} /> Model Analytics
          </button>
        </div>
        
        <div className="mt-auto">
          <div className="text-xs text-neutral-500 flex items-center gap-2 mb-2">
            <Settings size={14} /> System Status: <span className="text-emerald-500 font-bold">ONLINE</span>
          </div>
        </div>
      </aside>

      <main>
        <div className="container">
          {error && <div className="bg-red-900/50 border border-red-500 text-red-200 p-4 rounded-lg mb-6">Unable to load intelligence data: {error}</div>}
          
          {(page === 'risk' || page === 'routes') && (
            <>
              <section className="eyebrow">REAL-TIME INFERENCE ENGINE</section>
              <h1>{page === 'risk' ? 'Crime Hotspot Prediction' : 'Patrol Route Optimization'}</h1>
              <p className="lede">
                {page === 'risk' 
                  ? 'Estimate location-specific risk under selected temporal and crime-category conditions.'
                  : 'Calculate the most efficient routes connecting Bengaluru police stations to high-risk areas.'}
              </p>
              
              <section className="panel controls">
                <label>Day of week
                  <select value={form.day_of_week} onChange={e=>setForm({...form,day_of_week:e.target.value})}>
                    {DAYS.map(d=><option key={d}>{d}</option>)}
                  </select>
                </label>
                <label>Time
                  <input type="time" value={`${String(form.hour).padStart(2,'0')}:00`} onChange={e=>setForm({...form,hour:Number(e.target.value.split(':')[0])})}/>
                </label>
                <label>Month
                  <select value={form.month} onChange={e=>setForm({...form,month:Number(e.target.value)})}>
                    {MONTHS.map((m,i)=><option key={m} value={i+1}>{m}</option>)}
                  </select>
                </label>
                <label>Crime type
                  <select value={form.crime_type} onChange={e=>setForm({...form,crime_type:e.target.value})}>
                    {types.map(t=><option key={t}>{t}</option>)}
                  </select>
                </label>
                <button className="primary" disabled={loading || !form.crime_type} onClick={analyze}>
                  {loading ? 'Analyzing Data...' : 'Run Simulation'}
                </button>
              </section>

              {result ? (
                <>
                  <section className="metrics">
                    <Metric label="Overall risk" value={result.overall_risk} tone={riskClass[result.overall_risk]}/>
                    <Metric label="Top risky areas" value={String(result.top_risky_areas.length)} />
                    <Metric label="Most likely crime" value={result.top_risky_areas[0]?.likely_crime ?? '—'} />
                    <Metric label="Selected time" value={timeText} />
                  </section>
                  
                  <div className="panel mb-8 p-0 overflow-hidden" style={{ height: '500px' }}>
                    <RiskMap areas={result.top_risky_areas} focus={focus} routes={page === 'routes' ? routes : null} />
                  </div>
                  
                  {page === 'risk' && (
                    <div className="panel p-6">
                      <div className="section-title">
                        <div>
                          <span className="eyebrow">DYNAMIC RANKING</span>
                          <h2>Top 5 High-Risk Areas</h2>
                        </div>
                        <small>{result.model}</small>
                      </div>
                      
                      <div className="table-wrapper">
                        <table>
                          <thead>
                            <tr>
                              <th>Rank</th>
                              <th>Police Station Area</th>
                              <th>Risk Score (0-100)</th>
                              <th>Risk Level</th>
                              <th>Hist. Records</th>
                              <th>AI Assistant</th>
                            </tr>
                          </thead>
                          <tbody>
                            {result.top_risky_areas.map((area:any) => (
                              <tr key={area.area} className={focus?.area === area.area ? 'bg-neutral-800' : ''} onClick={() => setFocus(area)} style={{cursor: 'pointer'}}>
                                <td>#{area.rank}</td>
                                <td className="font-semibold text-brand-500">{area.area}</td>
                                <td className="font-mono">{area.risk_score.toFixed(1)}</td>
                                <td><span className={`badge ${riskClass[area.risk_level]}`}>{area.risk_level}</span></td>
                                <td>{area.crime_count}</td>
                                <td>
                                  <button
                                    onClick={(e) => {
                                      e.stopPropagation()
                                      setFocus(area)
                                      setPage('assistant')
                                    }}
                                    className="px-2.5 py-1 rounded bg-cyan-500/15 hover:bg-cyan-500/30 text-cyan-300 font-semibold text-xs border border-cyan-500/30 flex items-center gap-1 transition"
                                    title={`Chat with AI Assistant about ${area.area}`}
                                  >
                                    <Bot size={12} /> Chat
                                  </button>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {page === 'risk' && activeArea && (
                    <section
                      className="p-5 mt-6 border rounded-2xl flex flex-wrap items-center justify-between gap-4"
                      style={{
                        backgroundColor: '#11141B',
                        borderColor: '#292D36',
                      }}
                    >
                      <div className="flex items-center gap-3.5">
                        <div
                          className="w-10 h-10 rounded-xl flex items-center justify-center shrink-0"
                          style={{
                            backgroundColor: 'rgba(6, 182, 212, 0.12)',
                            border: '1px solid rgba(6, 182, 212, 0.3)',
                            color: '#06B6D4',
                          }}
                        >
                          <Bot size={22} className="animate-pulse" />
                        </div>
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="eyebrow text-cyan-400 m-0">CONVERSATIONAL RAG ASSISTANT</span>
                            <span
                              className="text-[10px] uppercase font-bold px-2 py-0.5 rounded-full"
                              style={{
                                backgroundColor: 'rgba(6, 182, 212, 0.1)',
                                color: '#38BDF8',
                                border: '1px solid rgba(6, 182, 212, 0.25)',
                              }}
                            >
                              Live Chat
                            </span>
                          </div>
                          <h3 className="text-base font-bold text-white m-0">
                            Have questions about {activeArea.area}?
                          </h3>
                          <p className="text-xs text-neutral-400 m-0">
                            Ask about safe transit routes, emergency hospitals, police stations, or solo travel precautions grounded in OpenStreetMap facts.
                          </p>
                        </div>
                      </div>
                      <button
                        onClick={() => setPage('assistant')}
                        className="flex items-center gap-2 px-4 py-2.5 rounded-xl text-xs font-bold text-[#0B0D12] transition shadow-lg cursor-pointer"
                        style={{
                          background: 'linear-gradient(135deg, #06B6D4, #3B82F6)',
                          boxShadow: '0 4px 14px rgba(6, 182, 212, 0.3)',
                        }}
                      >
                        <Bot size={15} />
                        <span>Chat with Assistant about {activeArea.area}</span>
                      </button>
                    </section>
                  )}
                  
                  {page === 'routes' && routes && (
                    <div className="panel p-6">
                      <div className="section-title">
                        <div>
                          <span className="eyebrow">GRAPH ALGORITHM</span>
                          <h2>Generated Patrol Routes</h2>
                        </div>
                        <small>NetworkX A* Routing</small>
                      </div>
                      <div className="table-wrapper">
                        <table>
                          <thead>
                            <tr>
                              <th>Station Origin</th>
                              <th>Target Hotspot</th>
                              <th>Action</th>
                            </tr>
                          </thead>
                          <tbody>
                            {routes.routes.map((r:any, i:number) => (
                              <tr key={i}>
                                <td className="font-semibold text-brand-500">{r.station.name}</td>
                                <td>{r.hotspot_area} (Rank #{r.hotspot_rank})</td>
                                <td><button className="px-3 py-1 bg-brand-500/20 text-brand-500 rounded text-xs font-bold border border-brand-500/50 hover:bg-brand-500/30">DISPATCH</button></td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </>
              ) : (
                <section className="empty">
                  <Activity size={48} className="mx-auto mb-4 opacity-50" />
                  <p>Choose conditions, then select <b>Run Simulation</b>.</p>
                  <p className="text-sm mt-2">The backend will run the cross-city XGBoost model and network optimization.</p>
                </section>
              )}
            </>
          )}

          {page === 'assistant' && (
            <div className="space-y-4">
              <section className="eyebrow text-cyan-400">CONVERSATIONAL RAG ASSISTANT</section>
              <h1 className="text-2xl font-bold text-white m-0">DST-CPRO AI Safety Assistant</h1>
              <p className="lede text-neutral-400 text-sm mt-1 mb-6">
                Real-time conversational civilian guidance powered by OpenStreetMap, Wikipedia, and Predictive ML.
              </p>

              <SafetyAssistantView
                initialLocation={activeArea?.area || 'Whitefield'}
                initialRiskScore={activeArea?.risk_score}
                initialRiskLevel={activeArea?.risk_level}
                crimeType={activeArea?.likely_crime || form.crime_type || 'Theft'}
                dayOfWeek={form.day_of_week}
                hour={form.hour}
                month={form.month}
                availableAreas={summary?.areas || result?.top_risky_areas?.map((a: any) => a.area) || []}
                availableCrimeTypes={types}
                onSelectArea={(newArea) => {
                  const found = result?.top_risky_areas?.find((a: any) => a.area === newArea)
                  if (found) setFocus(found)
                }}
                onSelectCrimeType={(newCrime) => {
                  setForm((prev) => ({ ...prev, crime_type: newCrime }))
                }}
              />
            </div>
          )}

          {page === 'performance' && performance && (
             <main className="performance">
               <span className="eyebrow">CROSS-CITY MODEL EVALUATION</span>
               <h1>Model Analytics</h1>
               <p className="lede"><b>Training:</b> Chicago Crime Data &nbsp; <b>Testing:</b> Bengaluru Synthetic</p>
               
               <div className="model-grid">
                 {[['XGBoost',performance.xgboost],['Random Forest',performance.random_forest]].map(([name,m]:any)=>(
                   <article className="panel" key={name}>
                     <div className="flex items-center gap-3 mb-2">
                       <BarChart2 className="text-brand-500" />
                       <h2 className="m-0 text-xl text-white">{name}</h2>
                     </div>
                     <strong className="score">{(m.accuracy*100).toFixed(2)}%</strong>
                     <small className="block text-neutral-400 font-bold tracking-widest uppercase mb-4 mt-1">Accuracy</small>
                     <p className="text-neutral-300"><b>{(m.f1_weighted*100).toFixed(2)}%</b> weighted F1</p>
                   </article>
                 ))}
               </div>
               
               {analytics && (
                 <section className="analytics mt-12">
                   <span className="eyebrow">SYNTHETIC BENGALURU DATA</span>
                   <h2>Distribution Analytics</h2>
                   <div className="chart-grid gap-6 mt-6">
                     <Chart title="Crime by hour" data={analytics.crime_by_hour} x="hour"/>
                     <Chart title="Top crime categories" data={analytics.top_crime_categories} x="type"/>
                   </div>
                 </section>
               )}
               
               <section className="panel limitation mt-8">
                 <h2 className="text-xl text-white mb-4">Interpretation</h2>
                 <p className="mb-4">{performance.cross_city_disclaimer}</p>
                 <p>{performance.limitation}</p>
               </section>
             </main>
          )} 
        </div>
      </main>
    </div>
    <footer>
      <div className="flex justify-between items-center max-w-[1400px] mx-auto">
        <span>DST-CPRO System Version 2.0.0 (Palantir Edition)</span>
        <span>Predictions generated using cross-city domain transfer. Not for validated real-world emergency response.</span>
      </div>
    </footer>
  </div>
}

function Metric({label,value,tone}:{label:string,value:string,tone?:string}) {
  return <article className="metric"><small>{label}</small><strong className={tone}>{value}</strong></article>
}

function Chart({title,data,x}:{title:string,data:any[],x:string}) {
  return <article className="panel chart">
    <h3>{title}</h3>
    <ResponsiveContainer width="100%" height={230}>
      <BarChart data={data}>
        <CartesianGrid stroke="#262626" vertical={false}/>
        <XAxis dataKey={x} tick={{fontSize:11, fill:'#737373'}} axisLine={{stroke:'#333'}} tickLine={false}/>
        <YAxis tick={{fontSize:11, fill:'#737373'}} axisLine={false} tickLine={false}/>
        <Tooltip cursor={{fill:'#1a1a1a'}} contentStyle={{backgroundColor:'#171717', borderColor:'#333', color:'#fff'}}/>
        <Bar dataKey="count" fill="#00f2fe" radius={[4,4,0,0]}/>
      </BarChart>
    </ResponsiveContainer>
  </article>
}

export default App

