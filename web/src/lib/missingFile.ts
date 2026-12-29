// A question about the reader's own data or paper that has no file with it cannot be answered: said before it is sent.

const OWN_FILE =
  /\b(?:(?:my|our|these|the\s+(?:attached|uploaded))\s+(?:\w+\s+)?(?:data|dataset|measurements?|csv|spreadsheet|file|paper|pdf)|(?:this|attached|uploaded)\s+(?:csv|dataset|spreadsheet|data\s+file|file|paper|pdf))\b/i;

/** True when the question speaks of a file ("fit this to my data", "read this paper") and carries none, nor numbers of its own. */
export function mentionsMissingFile(question: string, attachments: number): boolean {
  if (attachments > 0 || !OWN_FILE.test(question)) return false;
  if (/https?:\/\/|\b10\.\d{4,}\//.test(question)) return false; // a link or a DOI is the paper
  return (question.match(/[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?/g) ?? []).length < 8; // data typed into the question
}
