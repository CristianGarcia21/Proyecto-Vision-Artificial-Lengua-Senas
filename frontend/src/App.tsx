import { useEffect, useState } from 'react'
import { api } from './api/httpClient'
import type { Health } from './api/types'
import { LiveRecognitionPage } from './features/recognition/LiveRecognitionPage'
import { SegmentationLabPage } from './features/segmentation-lab/SegmentationLabPage'

type Tab = 'live' | 'lab'

export default function App() {
  const [tab, setTab] = useState<Tab>('live')
  const [health, setHealth] = useState<Health | null>(null)
  const [backendDown, setBackendDown] = useState(false)

  useEffect(() => {
    api
      .health()
      .then(setHealth)
      .catch(() => setBackendDown(true))
  }, [])

  return (
    <div className="app">
      <header>
        <h1>LSC Vision</h1>
        <p className="muted">Alfabeto dactilológico de la Lengua de Señas Colombiana</p>
        <nav>
          <button type="button" className={tab === 'live' ? 'active' : ''} onClick={() => setTab('live')}>
            En vivo
          </button>
          <button type="button" className={tab === 'lab' ? 'active' : ''} onClick={() => setTab('lab')}>
            Laboratorio de segmentación
          </button>
        </nav>
        <span className="muted small">
          {backendDown
            ? 'Backend no disponible'
            : health && `Backend v${health.version} · ${JSON.stringify(health.adapters)}`}
        </span>
      </header>
      <main>{tab === 'live' ? <LiveRecognitionPage /> : <SegmentationLabPage />}</main>
    </div>
  )
}
