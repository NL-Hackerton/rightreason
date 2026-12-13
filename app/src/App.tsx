import { useEffect, useState } from "react";
import { ModelStatusBadge } from "./components/ModelStatusBadge";
import { About } from "./pages/About";
import { DEMO_PREFILL, Home } from "./pages/Home";
import { Practice } from "./pages/Practice";
import { Summary } from "./pages/Summary";
import { Teacher } from "./pages/Teacher";

type Route = "home" | "practice" | "demo" | "summary" | "teacher" | "about";

function readRoute(): Route {
  const r = window.location.hash.replace(/^#\/?/, "") as Route;
  return ["practice", "demo", "summary", "teacher", "about"].includes(r) ? r : "home";
}

export default function App() {
  const [route, setRoute] = useState<Route>(readRoute);
  const [runStart, setRunStart] = useState(() => Date.now());

  useEffect(() => {
    const on = () => setRoute(readRoute());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [route]);

  const go = (r: Route) => {
    if (r === "practice" || r === "demo") setRunStart(Date.now());
    window.location.hash = r === "home" ? "/" : `/${r}`;
  };

  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <header className="top">
        <a href="#/" className="brand" aria-label="RightReason home">
          Right<span>Reason</span>
        </a>
        <nav aria-label="Main">
          <a href="#/practice" aria-current={route === "practice" ? "page" : undefined}>Student</a>
          <a href="#/teacher" aria-current={route === "teacher" ? "page" : undefined}>Teacher</a>
          <a href="#/about" aria-current={route === "about" ? "page" : undefined}>How it was tested</a>
        </nav>
        <ModelStatusBadge />
      </header>
      <main id="main">
        {route === "home" && <Home onStart={() => go("practice")} onDemo={() => go("demo")} />}
        {(route === "practice" || route === "demo") && (
          <Practice
            key={`${route}-${runStart}`}
            prefillFirst={route === "demo" ? DEMO_PREFILL : undefined}
            onFinish={() => go("summary")}
          />
        )}
        {route === "summary" && <Summary since={runStart} onTeacher={() => go("teacher")} onRestart={() => go("practice")} />}
        {route === "teacher" && <Teacher />}
        {route === "about" && <About />}
      </main>
      <footer className="foot">
        <p>
          RightReason · open source ·{" "}
          <a href="https://github.com/NL-Hackerton/rightreason">GitHub</a> · All analysis runs in your browser.
        </p>
      </footer>
    </>
  );
}
