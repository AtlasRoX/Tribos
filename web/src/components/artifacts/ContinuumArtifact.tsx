"use client";

// Solver studies (3D geometry, stress, circuit, flow): the picture, the values, and the checks that decide whether the
// values may be trusted. A study without its seal shows why, and no values: the backend does not send them.

import React from "react";
import { Box } from "lucide-react";
import { Card, Disclosure, GenericTable, Pill, Section, Stats, fmt, styles as ui } from "../agentic/ui";
import { checkLevels, pictureSrc, quantityLabel, requirementText, solverStudies, studyBadge, studyTitle, type SolverStudy } from "./continuumData";

function Study({ study }: { study: SolverStudy }) {
  const badge = studyBadge(study);
  const picture = pictureSrc(study);
  return (
    <Card
      icon={<Box style={{ width: 15, height: 15 }} />}
      title={studyTitle(study)}
      meta={<Pill tone={badge.tone}>{badge.text}</Pill>}
      label={studyTitle(study)}
      collapsible
      defaultOpen
    >
      {!study.verified && <p className={ui.warnNote}>{study.reason || "A required check did not pass."}</p>}
      {picture && (
        // eslint-disable-next-line @next/next/no-img-element -- an embedded data address, nothing to optimise
        <img src={picture} alt={`Picture of ${studyTitle(study)}`} style={{ width: "100%", height: "auto", borderRadius: 8, background: "#fff" }} />
      )}
      {study.quantities.length > 0 && (
        <Stats
          items={study.quantities.map((q) => {
            const { label, unit } = quantityLabel(q.name);
            return { label, value: fmt(q.value, 4), sub: unit || undefined, title: q.name };
          })}
        />
      )}
      {study.requirements.length > 0 && (
        <Section title="Requirements">
          <GenericTable
            rows={study.requirements.map((r) => ({
              Requirement: r.name.replace(/_/g, " "),
              Measured: r.value == null ? "no value" : `${fmt(r.value, 4)}${r.unit ? ` ${r.unit}` : ""}`,
              Required: requirementText(r),
              Met: r.passed ? "yes" : "no",
            }))}
          />
        </Section>
      )}
      <Section title="Checks">
        <ul style={{ margin: 0, paddingLeft: 18 }}>
          {checkLevels(study).map((l) => (
            <li key={l.level}>
              {l.level}: {l.passed} of {l.total} passed
              {l.failed.length > 0 && (
                <ul style={{ paddingLeft: 18 }}>
                  {l.failed.map((c) => (
                    <li key={c.name}>{`${c.name.replace(/_/g, " ")}: ${c.detail || fmt(c.value, 4)}`}</li>
                  ))}
                </ul>
              )}
            </li>
          ))}
        </ul>
      </Section>
      {study.assumptions.length > 0 && (
        <Section title="Assumed" hint="Values the question did not state">
          <ul style={{ margin: 0, paddingLeft: 18 }}>{study.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>
        </Section>
      )}
      {(study.notes.length > 0 || study.files.length > 0) && (
        <Disclosure summary="Limits and files">
          {study.notes.map((n) => <p key={n} className={ui.note}>{n}</p>)}
          <p className={ui.note}>Run {study.run_id}: {study.files.join(", ")}</p>
        </Disclosure>
      )}
    </Card>
  );
}

export function ContinuumArtifact({ data }: { data: unknown }) {
  return <>{solverStudies(data).map((s) => <Study key={s.run_id} study={s} />)}</>;
}

export default ContinuumArtifact;
