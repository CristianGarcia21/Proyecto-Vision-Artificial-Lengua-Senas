import { useState } from 'react'
import { LiveRecognitionPage } from './features/recognition/LiveRecognitionPage'
import { SegmentationLabPage } from './features/segmentation-lab/SegmentationLabPage'

type View = 'live' | 'lab'

export default function App() {
  const [view, setView] = useState<View>('live')

  if (view === 'lab') {
    return (
      <>
        <header className="topbar">
          <h1 className="brand">Laboratorio de segmentación</h1>
          <button type="button" className="pill" onClick={() => setView('live')}>
            Volver a Deletrea
          </button>
        </header>
        <SegmentationLabPage />
      </>
    )
  }

  return <LiveRecognitionPage onOpenLab={() => setView('lab')} />
}
