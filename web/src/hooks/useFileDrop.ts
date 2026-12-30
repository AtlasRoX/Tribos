"use client";

// Files dropped anywhere on the page, or pasted outside the composer: pictures go to the question, data files wait for
// their form, and a PDF waits until the user has said how it is meant.

import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { pushAlert } from "@/lib/alerts";
import { isAcceptedImage, isPdf } from "@/services/visionService";

interface Options {
  addImages: (files: File[]) => void;
  /** An answer is being written and the composer guides it: files are not taken. */
  blocked: boolean;
  textareaRef: RefObject<HTMLTextAreaElement | null>;
}

export function useFileDrop({ addImages, blocked, textareaRef }: Options) {
  // Images can be dropped anywhere on the page and pasted while focus is outside the composer; the latest addImages
  // is read through a ref so the window listeners are installed once.
  const addImagesRef = useRef(addImages);
  const imageInputBlockedRef = useRef(blocked);
  useEffect(() => {
    addImagesRef.current = addImages;
    imageInputBlockedRef.current = blocked;
  });
  const [imageDragActive, setImageDragActive] = useState(false);
  // Dropped data files, taken one after the other: each has its own form.
  const [droppedFiles, setDroppedFiles] = useState<File[]>([]);
  const droppedTaken = useCallback(() => setDroppedFiles((files) => files.slice(1)), []);
  // A dropped PDF is a paper to read or a scanned problem: only the user knows, and the two are read differently.
  const [droppedPdfs, setDroppedPdfs] = useState<File[]>([]);
  useEffect(() => {
    let depth = 0;
    // Any file: Windows gives a CSV the type of Excel and an HDF5 file none, so the name decides after the drop.
    const hasFile = (e: DragEvent) => Array.from(e.dataTransfer?.items ?? []).some((it) => it.kind === "file");
    const onEnter = (e: DragEvent) => {
      if (!hasFile(e) || imageInputBlockedRef.current) return;
      depth += 1;
      setImageDragActive(true);
    };
    const onOver = (e: DragEvent) => {
      if (hasFile(e)) e.preventDefault(); // also while blocked: the browser would open the file instead
    };
    const onLeave = () => {
      depth = Math.max(0, depth - 1);
      if (!depth) setImageDragActive(false);
    };
    const onDrop = (e: DragEvent) => {
      depth = 0;
      setImageDragActive(false);
      if (e.defaultPrevented) return; // the composer handled it
      const dropped = Array.from(e.dataTransfer?.files ?? []);
      if (!dropped.length) return;
      e.preventDefault();
      if (imageInputBlockedRef.current) {
        pushAlert({ tone: "info", title: "An answer is still being written", detail: "Add the file when it is finished." });
        return;
      }
      const files = dropped.filter((f) => isAcceptedImage(f) && !isPdf(f));
      if (files.length) addImagesRef.current(files);
      setDroppedPdfs(dropped.filter(isPdf));
      const data = dropped.filter((f) => !isAcceptedImage(f) && !isPdf(f));
      if (data.length) setDroppedFiles((waiting) => [...waiting, ...data]);
      textareaRef.current?.focus();
    };
    const onPaste = (e: ClipboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.closest("input, textarea, [contenteditable='true']") || imageInputBlockedRef.current)) return;
      const files = Array.from(e.clipboardData?.files ?? []).filter(isAcceptedImage);
      if (!files.length) return;
      e.preventDefault();
      addImagesRef.current(files);
      textareaRef.current?.focus();
    };
    window.addEventListener("dragenter", onEnter);
    window.addEventListener("dragover", onOver);
    window.addEventListener("dragleave", onLeave);
    window.addEventListener("drop", onDrop);
    document.addEventListener("paste", onPaste);
    return () => {
      window.removeEventListener("dragenter", onEnter);
      window.removeEventListener("dragover", onOver);
      window.removeEventListener("dragleave", onLeave);
      window.removeEventListener("drop", onDrop);
      document.removeEventListener("paste", onPaste);
    };
  }, [textareaRef]);

  return { imageDragActive, droppedFiles, setDroppedFiles, droppedPdfs, setDroppedPdfs, droppedTaken };
}
