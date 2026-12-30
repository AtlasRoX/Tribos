// The approaches a question can be answered with, as the page names them.

import { Cpu, GitBranch, MessagesSquare, Network, Route, Workflow } from "lucide-react";
import type { FrameworkOption } from "@/types/chat";

export const ORCHESTRATION_FRAMEWORK = "authoritative-react-compiler";
// The API's default when TRIBOS_DEFAULT_FRAMEWORK is unset: Auto routing (docs/agentic/auto-routing.md).
export const FALLBACK_DEFAULT_FRAMEWORK = "auto";

// Every framework the backend implements; descriptions are replaced by /api/frameworks when it answers.
export const FRAMEWORK_OPTIONS: FrameworkOption[] = [
  {
    id: "auto",
    title: "Auto",
    thinkingBadge: "Auto routing",
    badgeColor: "var(--domain-sky)",
    icon: Route,
    description:
      "Reads each question and picks the best architecture for it, then brings in critics to debate the draft when the evidence conflicts or the question is safety-critical.",
    available: true,
    recommended: true,
  },
  {
    id: "agentic-plan-execute",
    title: "Plan & Execute",
    thinkingBadge: "Agentic Planner",
    badgeColor: "var(--domain-violet)",
    icon: Workflow,
    description:
      "Breaks complex questions into steps, runs search & analysis tools in parallel, and double-checks claims against counter-evidence for maximum accuracy.",
    available: true,
  },
  {
    id: "multi-agent-supervisor",
    title: "Supervisor",
    thinkingBadge: "Supervisor",
    badgeColor: "var(--domain-sky)",
    icon: Network,
    description:
      "A central manager coordinates and delegates tasks to domain specialists (symbolic math, computation, simulation, reference data, literature).",
    available: true,
  },
  {
    id: "multi-agent-swarm",
    title: "Swarm",
    thinkingBadge: "Decentralized Swarm",
    badgeColor: "var(--nvidia-green)",
    icon: GitBranch,
    description:
      "Specialist agents collaborate peer-to-peer, handing control directly to each other until the question is answered.",
    available: true,
  },
  {
    id: "multi-agent-debate",
    title: "Debate",
    thinkingBadge: "Debate",
    badgeColor: "var(--domain-s2)",
    icon: MessagesSquare,
    description:
      "Multiple agents cross-examine and challenge each other's reasoning and evidence to eliminate bias and ensure rigorous conclusions.",
    available: true,
  },
  {
    id: "authoritative-react-compiler",
    title: "Classic Pipeline",
    thinkingBadge: "Authoritative Supervisor",
    badgeColor: "var(--accent-strong)",
    icon: Cpu,
    description:
      "A fixed, predictable 6-stage workflow that systematically gathers evidence, runs simulations, and audits findings.",
    available: true,
  },
];

export const FRAMEWORK_LABEL: Record<string, string> = {
  auto: "Auto",
  "authoritative-react-compiler": "Classic pipeline",
  "agentic-plan-execute": "Plan & execute",
  "multi-agent-supervisor": "Multi-agent supervisor",
  "multi-agent-swarm": "Multi-agent swarm",
  "multi-agent-debate": "Multi-agent debate",
  "conversational-direct": "Direct reply",
};
