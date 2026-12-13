import type { Choice } from "../content/types";
import { Tex } from "./Tex";

interface Props {
  name: string;
  choices: Choice[];
  value: string | null;
  onChange: (key: string) => void;
  disabled?: boolean;
  /** After answering: highlight the correct choice and the chosen one. */
  reveal?: boolean;
}

export function ChoiceList({ name, choices, value, onChange, disabled, reveal }: Props) {
  return (
    <div className="choices" role="radiogroup" aria-label="Answer options">
      {choices.map((c) => {
        const chosen = value === c.key;
        const cls = ["choice", chosen ? "chosen" : "", reveal && c.correct ? "is-correct" : "", reveal && chosen && !c.correct ? "is-wrong" : ""]
          .filter(Boolean)
          .join(" ");
        return (
          <label key={c.key} className={cls}>
            <input
              type="radio"
              name={name}
              value={c.key}
              checked={chosen}
              disabled={disabled}
              onChange={() => onChange(c.key)}
            />
            <span className="choice-key">{c.key}</span>
            <span className="choice-tex">
              <Tex tex={c.tex} />
            </span>
          </label>
        );
      })}
    </div>
  );
}
