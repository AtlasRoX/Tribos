"use client";

// A number field that can be typed in freely. While it has the focus it shows the text as typed: "-", "1e" and an empty
// field are on the way to a number, and writing the last valid number back over them turned "-0.02" into "0.01002".

import React, { useState } from "react";
import styles from "./Simulation.module.css";

type Props = Omit<React.InputHTMLAttributes<HTMLInputElement>, "value" | "onChange" | "type"> & {
  value: number;
  onValue: (value: number) => void;
};

export function NumberField({ value, onValue, ...rest }: Props) {
  const [typed, setTyped] = useState<string | null>(null);
  return (
    <input {...rest} type="number" step="any" className={styles.num} value={typed ?? value}
      onChange={(e) => {
        setTyped(e.target.value);
        if (Number.isFinite(e.target.valueAsNumber)) onValue(e.target.valueAsNumber);
      }}
      onBlur={() => setTyped(null)} />
  );
}
