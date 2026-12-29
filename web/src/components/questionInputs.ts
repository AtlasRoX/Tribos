import type { MessageImage } from "@/services/visionService";

/** The request field for a question that is asked again: what was read from its images when it was first sent. */
export function messageImageContext(images: MessageImage[] | undefined): { name: string; text: string }[] | undefined {
  const read = (images ?? []).flatMap((i) => (i.text?.trim() ? [{ name: i.name.slice(0, 120), text: i.text.trim() }] : []));
  return read.length ? read : undefined;
}
