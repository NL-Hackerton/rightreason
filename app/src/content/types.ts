export interface Choice {
  key: string;
  tex: string;
  correct?: boolean;
  misconception?: string;
  ruleAnswer?: boolean;
}

export interface MisconceptionInfo {
  name: string;
  description: string;
  canGiveCorrect: boolean;
}

export interface Item {
  id: string;
  template: number;
  topic: string;
  stem: string;
  choices: Choice[];
  correctReasoning: string;
  misconceptions: Record<string, MisconceptionInfo>;
}

export interface CheckItem {
  stem: string;
  choices: Choice[];
  why: string;
}

export interface Probe {
  rule: string;
  stem: string;
  choices: Choice[];
  reveal: string;
  explain: string;
  check: CheckItem;
}

export interface Nudge {
  prompt: string;
  hint: string;
}

export interface ProbeBank {
  probes: Record<string, Probe>;
  neither: Record<string, Nudge>;
  stretch: Record<string, CheckItem>;
}

export interface KeywordRule {
  label: string;
  any?: string[];
  all?: string[];
  answer?: string[];
}
