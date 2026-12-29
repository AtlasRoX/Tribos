"use client";

import React from "react";
import { Sigma } from "lucide-react";
import { Card, fmt, styles } from "../agentic/ui";
import type { FeatureArtifactProps } from "./registry";

export function MonteCarloArtifact({ data }: FeatureArtifactProps) {
  if (!data || typeof data !== "object") return null;
  const record = data as Record<string, unknown>;
  if (record.status !== "completed" || typeof record.estimate !== "number") return null;
  const rows = [
    ["Estimate", fmt(record.estimate, 6)], ["Sample-based standard error", record.standard_error == null ? null : fmt(record.standard_error, 3)],
    ["Samples", typeof record.num_samples === "number" ? record.num_samples.toLocaleString("en-US") : record.num_samples],
    ["Seed", record.seed], ["Generator", record.generator],
    ["Reference", record.reference == null ? null : fmt(record.reference, 6)],
    ["Discrepancy / SE", record.standard_errors_from_reference == null ? null : fmt(record.standard_errors_from_reference, 2)],
  ];
  return <Card title="Monte Carlo quadrature" label="Monte Carlo computation" icon={<Sigma size={17} />} collapsible>
    <div className={styles.tableScroll}><table className={styles.table}><tbody>
      {rows.filter(([, value]) => value !== null && value !== undefined).map(([key, value]) => <tr key={String(key)}>
        <th scope="row">{String(key)}</th><td>{String(value)}</td>
      </tr>)}
    </tbody></table></div>
    <p className={styles.note}>The standard error estimates sampling uncertainty; it does not certify an exact integral.</p>
  </Card>;
}
