import type { FrameAnalysis } from '../../api/types'

interface Props {
  analysis: FrameAnalysis | null
  fps: number
  word: string
  onClearWord: () => void
}

export function PredictionPanel({ analysis, fps, word, onClearWord }: Props) {
  const prediction = analysis?.hands[0]?.prediction ?? null

  return (
    <aside className="panel">
      <div className="letter">{prediction?.letter ?? '–'}</div>
      <p className="muted">
        {prediction ? `Confianza ${(prediction.confidence * 100).toFixed(1)}%` : 'Sin mano detectada'}
      </p>

      {prediction && prediction.top_k.length > 1 && (
        <ul className="top-k">
          {prediction.top_k.map(([letter, score]) => (
            <li key={letter}>
              <span>{letter}</span>
              <meter min={0} max={1} value={score} />
            </li>
          ))}
        </ul>
      )}

      <h3>Palabra</h3>
      <div className="word">{word || <span className="muted">…</span>}</div>
      <button type="button" onClick={onClearWord} disabled={!word}>
        Borrar
      </button>

      <h3>Rendimiento</h3>
      <dl className="stats">
        <dt>Respuestas/s</dt>
        <dd>{fps}</dd>
        <dt>Latencia del modelo</dt>
        <dd>{analysis ? `${analysis.latency_ms.toFixed(1)} ms` : '–'}</dd>
        <dt>Frames descartados</dt>
        <dd>{analysis?.dropped_frames ?? 0}</dd>
      </dl>
    </aside>
  )
}
