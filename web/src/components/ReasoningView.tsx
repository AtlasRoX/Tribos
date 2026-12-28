"use client";

import React, { memo, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { reasoningParagraphs, reasoningSpans } from "@/lib/reasoningText";
import { usePrefersReducedMotion } from "@/lib/useSmoothText";

/** Time constant of the glide: the text covers about two thirds of the way to its new place in this time. */
const GLIDE_MS = 110;
/** Scrolling down to within this distance of the newest line follows it again (about three lines). */
const RESUME_PX = 64;

const Paragraph = memo(function Paragraph({ text }: { text: string }) {
  return (
    <p>
      {reasoningSpans(text).map((span, i) => {
        if (span.kind === "strong") return <strong key={i}>{span.text}</strong>;
        if (span.kind === "code") return <code key={i}>{span.text}</code>;
        return <React.Fragment key={i}>{span.text}</React.Fragment>;
      })}
    </p>
  );
});

/**
 * The model's own thoughts. By default a small window of a few lines without a box: while the model thinks, the newest
 * lines glide up and fade out at the top; afterwards the first lines are shown, fading at the bottom. "Show all" opens
 * the full text in a scrollable area.
 */
export function ReasoningView({ text, live }: { text: string; live: boolean }) {
  const [open, setOpen] = useState(false);
  const [overflows, setOverflows] = useState(false);
  const regionId = useId();
  const windowRef = useRef<HTMLDivElement>(null);
  const textRef = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  const lastTop = useRef(0);
  const reducedMotion = usePrefersReducedMotion();
  const paragraphs = useMemo(() => reasoningParagraphs(text), [text]);

  // The small window: hold the newest line at its lower edge while live, the first line at its top edge afterwards.
  useLayoutEffect(() => {
    const frame = windowRef.current;
    const body = textRef.current;
    if (!frame || !body || open) return;
    let target = 0;
    let at: number | null = null;
    let raf = 0;
    let last = 0;
    const show = (y: number) => {
      at = y;
      body.style.transform = y ? `translateY(${-y}px)` : "";
    };
    // Follows a target that keeps moving: the faster the text grows, the faster it glides, so it never falls behind.
    const glide = (now: number) => {
      const left = target - (at ?? 0);
      const next = target - left * Math.exp(-Math.min(now - last, 100) / GLIDE_MS);
      last = now;
      show(Math.abs(target - next) < 0.5 ? target : next);
      raf = at === target ? 0 : requestAnimationFrame(glide);
    };
    const place = () => {
      const hidden = body.offsetHeight - frame.clientHeight;
      setOverflows(hidden > 1);
      target = live && hidden > 1 ? hidden : 0;
      // The first placement is immediate; only new lines glide.
      if (at === null || reducedMotion) show(target);
      else if (!raf && at !== target) {
        last = performance.now();
        raf = requestAnimationFrame(glide);
      }
    };
    place();
    const observer = new ResizeObserver(place);
    observer.observe(body);
    observer.observe(frame);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(raf);
      body.style.transform = "";
    };
  }, [open, live, reducedMotion]);

  // The full text: follow the newest line while live, unless the reader scrolled up.
  useLayoutEffect(() => {
    const frame = windowRef.current;
    if (frame && open && live && pinned.current) frame.scrollTop = frame.scrollHeight;
  }, [text, open, live]);

  const toggle = () => {
    pinned.current = true;
    lastTop.current = 0;
    if (open && windowRef.current) windowRef.current.scrollTop = 0;
    setOpen(!open);
  };

  return (
    <div className="reasoning">
      <div className="reasoning-head">
        <span>The model&apos;s own thoughts, not checked</span>
        {(overflows || open) && (
          <button type="button" className="thinking-step-more reasoning-toggle" aria-expanded={open} aria-controls={regionId} onClick={toggle}>
            {open ? "Show less" : "Show all"}
          </button>
        )}
      </div>
      <div
        id={regionId}
        ref={windowRef}
        className="reasoning-window"
        data-open={open}
        data-fade={open || !overflows ? undefined : live ? "top" : "bottom"}
        role="region"
        aria-label="Model reasoning"
        tabIndex={open ? 0 : undefined}
        // Only the reader's own input stops the following; the browser also moves the text when its height changes.
        onWheel={(e) => {
          if (e.deltaY < 0) pinned.current = false;
        }}
        onTouchMove={() => {
          pinned.current = false;
        }}
        onKeyDown={(e) => {
          if (["ArrowUp", "PageUp", "Home"].includes(e.key)) pinned.current = false;
        }}
        onPointerDown={(e) => {
          // The scroll bar belongs to the area itself, the text to its child.
          if (e.target === e.currentTarget) pinned.current = false;
        }}
        onScroll={(e) => {
          const el = e.currentTarget;
          // Scrolling back down to the newest line resumes the following.
          if (el.scrollTop > lastTop.current && el.scrollHeight - el.scrollTop - el.clientHeight < RESUME_PX) pinned.current = true;
          lastTop.current = el.scrollTop;
        }}
      >
        <div ref={textRef} className={`reasoning-text${live ? " reasoning-text-live" : ""}`}>
          {paragraphs.map((p, i) => (
            <Paragraph key={i} text={p} />
          ))}
        </div>
      </div>
    </div>
  );
}
