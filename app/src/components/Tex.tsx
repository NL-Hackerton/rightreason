import katex from "katex";
import "katex/dist/katex.min.css";
import { useMemo } from "react";

function render(tex: string): string {
  return katex.renderToString(tex, { throwOnError: false, output: "htmlAndMathml" });
}

/** Text with inline math delimited by \( ... \). */
export function RichText({ text, className }: { text: string; className?: string }) {
  const html = useMemo(() => {
    const parts = text.split(/(\\\(.*?\\\))/gs);
    return parts
      .map((p) => {
        if (p.startsWith("\\(") && p.endsWith("\\)")) return render(p.slice(2, -2));
        return p.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/\n/g, "<br/>");
      })
      .join("");
  }, [text]);
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}

/** A bare TeX expression, e.g. an answer option. */
export function Tex({ tex }: { tex: string }) {
  const html = useMemo(() => render(tex), [tex]);
  return <span dangerouslySetInnerHTML={{ __html: html }} />;
}
