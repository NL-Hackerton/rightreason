import { useEffect, useState } from "react";
import { engine, type ModelStatus } from "../ml/engine";

export function useModelStatus(): ModelStatus {
  const [s, setS] = useState<ModelStatus>(engine.status);
  useEffect(() => {
    engine.start();
    return engine.subscribe(setS);
  }, []);
  return s;
}

export function ModelStatusBadge() {
  const s = useModelStatus();
  if (s.state === "ready") {
    return (
      <span className="badge badge-good" title="All analysis runs on this device. Nothing you type leaves the browser.">
        On-device model ready
      </span>
    );
  }
  if (s.state === "failed") {
    return (
      <span className="badge badge-warn" title={s.error}>
        Keyword mode (model unavailable)
      </span>
    );
  }
  const pct = s.total ? Math.round((100 * s.loaded) / s.total) : 0;
  return (
    <span className="badge" title="Until the model finishes loading, a keyword checker gives instant feedback.">
      Loading model {pct}% · keyword mode
    </span>
  );
}
