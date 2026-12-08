import { Circle, MapContainer, Popup, TileLayer, Tooltip, useMap, Polyline } from 'react-leaflet'
import { useEffect, useRef } from 'react'
import L from 'leaflet'

const colors: Record<string, string> = { LOW: '#22c55e', MEDIUM: '#f59e0b', HIGH: '#ef4444', CRITICAL: '#991b1b' }

function FlyTo({ area, routes }: { area: any, routes: any }) {
  const map = useMap()
  useEffect(() => { 
    if (area) {
      map.flyTo([area.latitude, area.longitude], 13, { duration: 0.8 }) 
    } else if (routes && routes.routes.length > 0) {
      // Fit bounds to the first route
      const r = routes.routes[0];
      if (r.path_coordinates.length > 0) {
        map.flyTo(r.path_coordinates[0], 12, { duration: 0.8 });
      }
    }
  }, [area, routes, map])
  return null
}

export function RiskMap({ areas, focus, routes }: { areas: any[], focus: any, routes?: any }) {
  return <div className="map-wrap"><MapContainer center={[12.9716, 77.5946]} zoom={11} scrollWheelZoom className="map">
    {/* Using OSM with CSS inversion for a free dark mode map without API keys */}
    <TileLayer 
      attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OSM</a>' 
      url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png" 
      className="dark-tiles"
    />
    <FlyTo area={focus} routes={routes} />
    
    {areas.map((area) => <RiskCircle key={`${area.area}-${area.rank ?? area.hotspot_id}`} area={area} focus={focus} />)}
    
    {routes && routes.routes.map((route: any, i: number) => (
      <Polyline 
        key={`route-${i}`} 
        positions={route.path_coordinates} 
        pathOptions={{ color: '#00f2fe', weight: 4, opacity: 0.8, className: 'animated-route' }} 
      />
    ))}
    
    {routes && routes.stations.map((station: any) => (
      <Circle 
        key={station.id} 
        center={[station.latitude, station.longitude]} 
        radius={300} 
        pathOptions={{ color: '#00f2fe', fillColor: '#00f2fe', fillOpacity: 0.6 }}
      >
        <Tooltip direction="top" permanent>{station.name}</Tooltip>
      </Circle>
    ))}
  </MapContainer>
  <div className="legend">
    {Object.entries(colors).map(([label,color]) => <span key={label}><i style={{background:color, boxShadow: `0 0 8px ${color}`}} />{label}</span>)}
    {routes && <span><i style={{background:'#00f2fe', borderRadius: 0, width: '12px', height: '3px', boxShadow: '0 0 8px #00f2fe'}} />Patrol Route</span>}
    {routes && <span><i style={{background:'#00f2fe', borderRadius: '50%'}} />Police Station</span>}
  </div></div>
}

function RiskCircle({ area, focus }: { area: any, focus: any }) {
  const map = useMap(); const circle = useRef<L.Circle>(null)
  useEffect(() => { if (focus?.area === area.area) { map.flyTo([area.latitude, area.longitude], 14, { duration: .8 }); circle.current?.openPopup() } }, [focus, area, map])
  const radius = Math.max(200, Math.min(1000, (area.crime_count ?? 100) * 5));
  const glow = colors[area.risk_level] ?? '#991b1b';
  
  return <Circle ref={circle} center={[area.latitude, area.longitude]} radius={radius} pathOptions={{ color: glow, fillColor: glow, fillOpacity: 0.4, className: 'glowing-circle' }}>
    <Tooltip direction="top">{area.area ?? area.hotspot_id} · {area.risk_level}</Tooltip>
    <Popup><strong>{area.area ?? area.hotspot_id}</strong><br/>Risk Level: {area.risk_level}<br/>Risk Score: {Number(area.risk_score).toFixed(1)} / 100<br/>Crime count: {area.crime_count}<br/>Likely crime: {area.likely_crime ?? area.dominant_crime}<br/><small>{Number(area.latitude).toFixed(5)}, {Number(area.longitude).toFixed(5)}</small></Popup>
  </Circle>
}
