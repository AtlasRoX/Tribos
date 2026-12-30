"use client";

// The images of the next question: each is read into text on the server and reviewed before sending (visionService).

import { useState } from "react";
import { pushAlert } from "@/lib/alerts";
import type { AuthHeaders } from "@/services/apiClient";
import { MAX_IMAGES, cropImage, isAcceptedImage, makeThumbnail, precheckImage, readImage, rotateImage, type ComposerImage } from "@/services/visionService";

interface Options {
  backendUrl: string;
  authHeaders: AuthHeaders;
  noteAuthStatus: (status: number, detail?: string) => void;
}

export function useComposerImages({ backendUrl, authHeaders, noteAuthStatus }: Options) {
  const [composerImages, setComposerImages] = useState<ComposerImage[]>([]);

  /** Adds images to the question and reads each one into text on the server. */
  const addImages = (files: File[]) => {
    const room = MAX_IMAGES - composerImages.length;
    const picked = files.filter(isAcceptedImage).slice(0, Math.max(0, room));
    const left = files.filter((f) => !picked.includes(f));
    if (left.length) {
      pushAlert({
        tone: "error",
        title: left.length === 1 ? `${left[0].name} was not added` : `${left.length} files were not added`,
        detail: left.some(isAcceptedImage) ? `A question takes at most ${MAX_IMAGES} images.` : "Use a PNG, JPEG, WebP, BMP or TIFF image, or a PDF.",
      });
    }
    for (const file of picked) {
      const problem = precheckImage(file);
      const key = `img_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
      const name =
        file.name && file.name !== "image.png"
          ? file.name
          : `pasted-${new Date().toISOString().slice(11, 19).replace(/:/g, "")}.png`;
      const item: ComposerImage = {
        key,
        name,
        kind: file.type === "application/pdf" ? "pdf" : "image",
        file,
        previewUrl: URL.createObjectURL(file),
        thumbUrl: "",
        status: problem ? "error" : "reading",
        text: "",
        error: problem ?? undefined,
      };
      setComposerImages((prev) => [...prev, item]);
      const patch = (p: Partial<ComposerImage>) =>
        setComposerImages((prev) => prev.map((i) => (i.key === key ? { ...i, ...p } : i)));
      void makeThumbnail(file).then((thumbUrl) => patch({ thumbUrl }));
      if (item.kind === "image") void makeThumbnail(file, 1400).then((viewUrl) => patch({ viewUrl }));
      if (problem) continue;
      readImage(backendUrl, authHeaders, file, { onStatus: noteAuthStatus })
        .then((reading) => patch({ status: "ready", reading, text: reading.text }))
        .catch((err: unknown) => patch({ status: "error", error: err instanceof Error ? err.message : String(err) }));
    }
  };

  /** Rotates or crops an attached image in the browser and reads the result again. */
  const editImage = async (key: string, edit: { rotate: true } | { crop: { x: number; y: number; w: number; h: number } }) => {
    const current = composerImages.find((i) => i.key === key);
    if (!current?.file || current.kind === "pdf") return;
    const file = "rotate" in edit ? await rotateImage(current.file) : await cropImage(current.file, edit.crop);
    const previewUrl = URL.createObjectURL(file);
    URL.revokeObjectURL(current.previewUrl);
    const patch = (p: Partial<ComposerImage>) =>
      setComposerImages((prev) => prev.map((i) => (i.key === key ? { ...i, ...p } : i)));
    patch({ file, previewUrl, status: "reading", reading: undefined, text: "", error: undefined });
    void makeThumbnail(file).then((thumbUrl) => patch({ thumbUrl }));
    void makeThumbnail(file, 1400).then((viewUrl) => patch({ viewUrl }));
    readImage(backendUrl, authHeaders, file, { onStatus: noteAuthStatus })
      .then((reading) => patch({ status: "ready", reading, text: reading.text }))
      .catch((err: unknown) => patch({ status: "error", error: err instanceof Error ? err.message : String(err) }));
  };

  const removeImage = (key: string) =>
    setComposerImages((prev) => {
      const gone = prev.find((i) => i.key === key);
      if (gone) URL.revokeObjectURL(gone.previewUrl);
      return prev.filter((i) => i.key !== key);
    });

  const clearComposerImages = () =>
    setComposerImages((prev) => {
      prev.forEach((i) => URL.revokeObjectURL(i.previewUrl));
      return [];
    });

  return { composerImages, setComposerImages, addImages, editImage, removeImage, clearComposerImages };
}
