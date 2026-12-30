"use client";

// The light or dark theme: read from the document (set before the first paint) and kept in this browser.

import { useEffect, useState } from "react";

export function useTheme() {
  const [theme, setTheme] = useState<"dark" | "light">("dark");

  // Sync theme with localStorage & document root
  useEffect(() => {
    try {
      const active = (document.documentElement.getAttribute("data-theme") as "dark" | "light") ||
        (localStorage.getItem("tribos-theme") as "dark" | "light") ||
        "dark";
      setTheme(active);
    } catch {
      // Fallback
    }
  }, []);

  const toggleTheme = () => {
    const current = (document.documentElement.getAttribute("data-theme") as "dark" | "light") || theme;
    const nextTheme = current === "dark" ? "light" : "dark";
    setTheme(nextTheme);
    try {
      localStorage.setItem("tribos-theme", nextTheme);
    } catch {
      // ignore storage error
    }
    document.documentElement.classList.remove("light", "dark");
    document.documentElement.classList.add(nextTheme);
    document.documentElement.setAttribute("data-theme", nextTheme);
  };

  return { theme, toggleTheme };
}
