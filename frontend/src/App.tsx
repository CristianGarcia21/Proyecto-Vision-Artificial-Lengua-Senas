import { useEffect, useState } from 'react'
import { CapturePage } from './features/capture/CapturePage'
import { LiveRecognitionPage } from './features/recognition/LiveRecognitionPage'
import { SegmentationLabPage } from './features/segmentation-lab/SegmentationLabPage'

type View = 'live' | 'lab' | 'capture'

/** La página de fotos propias tiene su propia dirección: http://localhost:5173/#/captura */
const CAPTURE_HASH = '#/captura'

const viewFromHash = (): View => (window.location.hash === CAPTURE_HASH ? 'capture' : 'live')

export default function App() {
  const [view, setView] = useState<View>(viewFromHash)

  useEffect(() => {
    const onHashChange = () => setView(viewFromHash())
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  const openCapture = () => {
    window.location.hash = CAPTURE_HASH
  }
  const backToLive = () => {
    window.history.pushState(null, '', window.location.pathname + window.location.search)
    setView('live')
  }

  if (view === 'capture') return <CapturePage onBack={backToLive} />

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

  return <LiveRecognitionPage onOpenLab={() => setView('lab')} onOpenCapture={openCapture} />
}
